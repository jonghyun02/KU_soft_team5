"""실시간 동시통역용 Block-Causal Whisper 오디오 인코더, 50Hz->12.5Hz 어댑터, Log-Mel 추출기 및 Mimi 코드북 초기화 모듈."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from libs.codec import resample_wav
from libs.layers import RMSNormFP32

WHISPER_SAMPLE_RATE = 16_000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_MEL_FRAMES_PER_EDARCH_FRAME = 8  # 100Hz / 12.5Hz = 8
WHISPER_ENC_FRAMES_PER_EDARCH_FRAME = 4  # 50Hz / 12.5Hz = 4

_MEL_FBANK_CACHE: dict[tuple[int, str, str], torch.Tensor] = {}
_HANN_WIN_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _get_whisper_mel_filters(
    n_mels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """OpenAI/HuggingFace Whisper 규격(16kHz, n_fft=400, Slaney 정규화)의 Mel 필터뱅크를 캐싱해 반환합니다."""
    key = (int(n_mels), str(device), str(dtype))
    fb = _MEL_FBANK_CACHE.get(key)
    if fb is None:
        if len(_MEL_FBANK_CACHE) >= 16:
            _MEL_FBANK_CACHE.clear()
        fb_cpu = torchaudio.functional.melscale_fbanks(
            n_freqs=WHISPER_N_FFT // 2 + 1,
            f_min=0.0,
            f_max=float(WHISPER_SAMPLE_RATE) / 2.0,
            n_mels=int(n_mels),
            sample_rate=WHISPER_SAMPLE_RATE,
            norm="slaney",
            mel_scale="slaney",
        )  # [201, n_mels]
        fb = fb_cpu.t().contiguous().to(device=device, dtype=dtype)  # [n_mels, 201]
        _MEL_FBANK_CACHE[key] = fb
    return fb


def _get_hann_window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Whisper STFT용 400샘플 Hann 윈도우를 캐싱해 반환합니다."""
    key = (str(device), str(dtype))
    win = _HANN_WIN_CACHE.get(key)
    if win is None:
        if len(_HANN_WIN_CACHE) >= 16:
            _HANN_WIN_CACHE.clear()
        win = torch.hann_window(WHISPER_N_FFT, device=device, dtype=dtype)
        _HANN_WIN_CACHE[key] = win
    return win


def extract_whisper_log_mel(
    waveform: torch.Tensor,
    orig_sr: int = 24_000,
    n_mels: int = 80,
    target_edarch_frames: Optional[int] = None,
) -> torch.Tensor:
    """임의 길이 오디오 파형(`[L]` 또는 `[B, L]`)에서 Whisper 규격 100Hz Log-Mel 스펙트로그램을 추출합니다.

    `target_edarch_frames` 지정 시 정확히 `8 * target_edarch_frames` Mel 프레임 길이로 정렬합니다.
    """
    squeeze_batch = waveform.ndim == 1
    if waveform.ndim == 3:
        if waveform.shape[1] != 1:
            waveform = waveform.mean(dim=1)
        else:
            waveform = waveform.squeeze(1)
    elif squeeze_batch:
        waveform = waveform.unsqueeze(0)

    wav = waveform.float()
    if orig_sr != WHISPER_SAMPLE_RATE:
        wav = resample_wav(wav, orig_sr, WHISPER_SAMPLE_RATE)

    if target_edarch_frames is not None:
        target_samples = int(target_edarch_frames) * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME * WHISPER_HOP_LENGTH
        cur_samples = int(wav.shape[-1])
        if cur_samples < target_samples:
            wav = F.pad(wav, (0, target_samples - cur_samples))
        elif cur_samples > target_samples:
            wav = wav[:, :target_samples]
    else:
        rem = int(wav.shape[-1]) % (WHISPER_MEL_FRAMES_PER_EDARCH_FRAME * WHISPER_HOP_LENGTH)
        if rem != 0:
            wav = F.pad(wav, (0, WHISPER_MEL_FRAMES_PER_EDARCH_FRAME * WHISPER_HOP_LENGTH - rem))

    win = _get_hann_window(wav.device, torch.float32)
    stft = torch.stft(
        wav,
        n_fft=WHISPER_N_FFT,
        hop_length=WHISPER_HOP_LENGTH,
        win_length=WHISPER_N_FFT,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().pow(2)  # [B, 201, T_mel]
    filters = _get_whisper_mel_filters(n_mels, wav.device, torch.float32)
    mel_spec = torch.matmul(filters, magnitudes)  # [B, n_mels, T_mel]

    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    max_per_sample = log_spec.amax(dim=(1, 2), keepdim=True)
    log_spec = torch.maximum(log_spec, max_per_sample - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    if target_edarch_frames is not None:
        want_mel = int(target_edarch_frames) * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME
        cur_mel = int(log_spec.shape[-1])
        if cur_mel < want_mel:
            log_spec = F.pad(log_spec, (0, want_mel - cur_mel), value=0.0)
        elif cur_mel > want_mel:
            log_spec = log_spec[:, :, :want_mel]

    return log_spec.squeeze(0) if squeeze_batch else log_spec


def apply_spec_augment(
    mel: torch.Tensor,
    freq_mask_param: int = 12,
    time_mask_param: int = 24,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """Whisper 입력 Log-Mel `[B, n_mels, T_mel]`에 경량 SpecAugment(주파수·시간 마스킹)를 적용합니다."""
    if mel.ndim != 3:
        return mel
    bsz, n_mels, t_mel = mel.shape
    out = mel.clone()
    fill_val = out.mean(dim=(1, 2), keepdim=True)
    for b in range(bsz):
        fv = fill_val[b]
        for _ in range(num_freq_masks):
            f_len = int(torch.randint(0, min(freq_mask_param, n_mels) + 1, (1,)).item())
            if f_len > 0 and n_mels > f_len:
                f0 = int(torch.randint(0, n_mels - f_len + 1, (1,)).item())
                out[b, f0 : f0 + f_len, :] = fv
        max_t = min(time_mask_param, max(1, t_mel // 8))
        for _ in range(num_time_masks):
            t_len = int(torch.randint(0, max_t + 1, (1,)).item())
            if t_len > 0 and t_mel > t_len:
                t0 = int(torch.randint(0, t_mel - t_len + 1, (1,)).item())
                out[b, :, t0 : t0 + t_len] = fv
    return out


def build_block_causal_mask(
    seq_len: int,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """청크 내부 양방향·미래 청크 차단(`(j // chunk_size) <= (i // chunk_size)`) 불리언 마스크를 생성합니다."""
    if chunk_size <= 0:
        return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    idx = torch.arange(seq_len, device=device)
    chunk_ids = idx // int(chunk_size)
    return chunk_ids[:, None] >= chunk_ids[None, :]


@dataclass
class WhisperLayerKVCache:
    """실시간 청크 스트리밍 Whisper 인코더용 단일 층 Key/Value 캐시입니다."""

    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    offset: int = 0


class _WhisperEncoderLayer(nn.Module):
    """HuggingFace WhisperEncoderLayer와 수치적으로 동일한 Pre-LN MHA + GELU FFN 블록(KV 캐시 지원)입니다."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads

        self.self_attn_layer_norm = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=True)

        self.final_layer_norm = nn.LayerNorm(self.d_model)
        self.fc1 = nn.Linear(self.d_model, int(ffn_dim), bias=True)
        self.fc2 = nn.Linear(int(ffn_dim), self.d_model, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[WhisperLayerKVCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        h = self.self_attn_layer_norm(hidden_states)

        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            if kv_cache.k is None:
                k_full, v_full = k, v
            else:
                k_full = torch.cat([kv_cache.k, k], dim=2)
                v_full = torch.cat([kv_cache.v, v], dim=2)
            kv_cache.k, kv_cache.v = k_full, v_full
            kv_cache.offset += seq_len
            # 스트리밍 청크 단위: 현재 청크는 과거 모든 캐시 + 현재 청크 전체를 양방향 참조 (= Block-Causal 마스크와 동일)
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        hidden_states = residual + self.out_proj(attn_out)

        residual = hidden_states
        h = self.final_layer_norm(hidden_states)
        h = self.fc2(F.gelu(self.fc1(h)))
        return residual + h


class BlockCausalWhisperEncoder(nn.Module):
    """사전학습 Whisper 인코더에 Block-Causal 마스킹, 30초 초과 분할 처리, 청크 KV 캐시 스트리밍을 결합한 모듈입니다."""

    def __init__(
        self,
        num_mel_bins: int = 80,
        d_model: int = 768,
        encoder_layers: int = 12,
        encoder_attention_heads: int = 12,
        encoder_ffn_dim: int = 3072,
        max_source_positions: int = 1500,
        chunk_frames_12_5hz: int = 4,
    ):
        super().__init__()
        self.num_mel_bins = int(num_mel_bins)
        self.d_model = int(d_model)
        self.encoder_layers = int(encoder_layers)
        self.encoder_attention_heads = int(encoder_attention_heads)
        self.encoder_ffn_dim = int(encoder_ffn_dim)
        self.max_source_positions = int(max_source_positions)
        self.chunk_frames_12_5hz = max(0, int(chunk_frames_12_5hz))
        self.chunk_size_50hz = self.chunk_frames_12_5hz * WHISPER_ENC_FRAMES_PER_EDARCH_FRAME
        self.gradient_checkpointing: bool = False

        self.conv1 = nn.Conv1d(self.num_mel_bins, self.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(self.max_source_positions, self.d_model)
        self.layers = nn.ModuleList(
            [
                _WhisperEncoderLayer(
                    d_model=self.d_model,
                    num_heads=self.encoder_attention_heads,
                    ffn_dim=self.encoder_ffn_dim,
                )
                for _ in range(self.encoder_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(self.d_model)

    def init_kv_caches(self) -> list[WhisperLayerKVCache]:
        """스트리밍 추론용 층별 KV 캐시 리스트를 초기화합니다."""
        return [WhisperLayerKVCache() for _ in range(self.encoder_layers)]

    def _window_size_50hz(self) -> int:
        """위치 임베딩 한계(`max_source_positions`) 내에서 청크 크기의 배수로 정렬된 최대 윈도우 프레임 수(50Hz)를 반환합니다."""
        if self.chunk_size_50hz > 0:
            win = (self.max_source_positions // self.chunk_size_50hz) * self.chunk_size_50hz
            return max(self.chunk_size_50hz, win)
        return self.max_source_positions

    def _run_conv_frontend(
        self,
        mel_win: torch.Tensor,
        use_block_causal: bool,
    ) -> torch.Tensor:
        """Conv1+Conv2 프론트엔드를 실행합니다. Block-Causal 모드에서는 청크 경계에 미래 프레임이 스며들지 않도록 직전 2프레임 좌측 문맥만 공유합니다."""
        if not use_block_causal or self.chunk_size_50hz <= 0:
            h = F.gelu(self.conv1(mel_win))
            return F.gelu(self.conv2(h))

        chunk_mel = self.chunk_size_50hz * 2
        total_mel = int(mel_win.shape[-1])
        if total_mel <= chunk_mel:
            h = F.gelu(self.conv1(mel_win))
            return F.gelu(self.conv2(h))

        parts: list[torch.Tensor] = []
        left_ctx: Optional[torch.Tensor] = None
        for start in range(0, total_mel, chunk_mel):
            cur = mel_win[:, :, start : start + chunk_mel]
            cur_50 = int(cur.shape[-1]) // 2
            if left_ctx is not None:
                h_c = F.gelu(self.conv1(torch.cat([left_ctx, cur], dim=-1)))
                h_c = F.gelu(self.conv2(h_c))[:, :, -cur_50:]
            else:
                h_c = F.gelu(self.conv1(cur))
                h_c = F.gelu(self.conv2(h_c))
            parts.append(h_c)
            left_ctx = cur[:, :, -2:] if cur.shape[-1] >= 2 else cur
        return torch.cat(parts, dim=-1)

    def _encode_single_window(
        self,
        mel_win: torch.Tensor,
        use_block_causal: bool = True,
    ) -> torch.Tensor:
        """최대 30초(`max_source_positions`) 이내 단일 Log-Mel 윈도우 `[B, n_mels, T_mel]`를 50Hz 특징 `[B, T_50, D]`로 인코딩합니다."""
        h = self._run_conv_frontend(mel_win, use_block_causal=use_block_causal)
        h = h.permute(0, 2, 1)  # [B, T_50, D]
        seq_len = int(h.shape[1])
        pos = torch.arange(seq_len, device=h.device)
        h = h + self.embed_positions(pos).to(dtype=h.dtype)

        attn_mask: Optional[torch.Tensor] = None
        if use_block_causal and self.chunk_size_50hz > 0:
            attn_mask = build_block_causal_mask(seq_len, self.chunk_size_50hz, device=h.device)

        use_ckpt = self.gradient_checkpointing and self.training and h.requires_grad
        for layer in self.layers:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, attn_mask, None, use_reentrant=False
                )
            else:
                h = layer(h, attn_mask=attn_mask, kv_cache=None)
        return self.layer_norm(h)

    def forward(
        self,
        mel: torch.Tensor,
        use_block_causal: bool = True,
    ) -> torch.Tensor:
        """임의 길이 Log-Mel `[B, n_mels, T_mel]`을 30초 윈도우 자동 분할 + Block-Causal 마스크로 인코딩해 `[B, T_50, D]`를 반환합니다."""
        if mel.shape[-1] % 2 != 0:
            mel = F.pad(mel, (0, 1))
        win_50 = self._window_size_50hz()
        win_mel = win_50 * 2
        total_mel = int(mel.shape[-1])
        if total_mel <= win_mel:
            return self._encode_single_window(mel, use_block_causal=use_block_causal)

        chunks: list[torch.Tensor] = []
        for start in range(0, total_mel, win_mel):
            sub_mel = mel[:, :, start : start + win_mel]
            chunks.append(self._encode_single_window(sub_mel, use_block_causal=use_block_causal))
        return torch.cat(chunks, dim=1)

    @torch.no_grad()
    def encode_streaming_chunk(
        self,
        mel_chunk: torch.Tensor,
        kv_caches: list[WhisperLayerKVCache],
        left_mel_context: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[WhisperLayerKVCache]]:
        """스트리밍 추론 시 새 청크(`mel_chunk: [B, n_mels, C_mel]`)만 증분 인코딩합니다.

        30초 위치 임베딩 한계 도달 시 학습 시 윈도우 분할 규약과 동일하게 캐시를 자동 리셋합니다.
        """
        chunk_mel_len = int(mel_chunk.shape[-1])
        if chunk_mel_len % 2 != 0:
            mel_chunk = F.pad(mel_chunk, (0, 1))
            chunk_mel_len += 1
        chunk_50_len = chunk_mel_len // 2

        win_50 = self._window_size_50hz()
        cur_offset = kv_caches[0].offset if kv_caches else 0
        if cur_offset + chunk_50_len > win_50:
            kv_caches = self.init_kv_caches()
            cur_offset = 0
            left_mel_context = None

        if left_mel_context is not None and left_mel_context.shape[-1] > 0:
            ctx_len = int(left_mel_context.shape[-1])
            if ctx_len % 2 != 0:
                left_mel_context = left_mel_context[:, :, 1:]
                ctx_len = int(left_mel_context.shape[-1])
            mel_in = torch.cat([left_mel_context, mel_chunk], dim=-1)
            h = F.gelu(self.conv1(mel_in))
            h = F.gelu(self.conv2(h))
            h = h[:, :, -chunk_50_len:]
        else:
            h = F.gelu(self.conv1(mel_chunk))
            h = F.gelu(self.conv2(h))

        h = h.permute(0, 2, 1)  # [B, C_50, D]
        pos = torch.arange(cur_offset, cur_offset + chunk_50_len, device=h.device)
        h = h + self.embed_positions(pos).to(dtype=h.dtype)

        for layer, cache in zip(self.layers, kv_caches):
            h = layer(h, attn_mask=None, kv_cache=cache)
        return self.layer_norm(h), kv_caches

    def load_weights_from_hf_whisper_encoder(self, hf_encoder: nn.Module) -> None:
        """HuggingFace `WhisperEncoder` 가중치를 수치 오차 없이 복사합니다."""
        with torch.no_grad():
            self.conv1.weight.copy_(hf_encoder.conv1.weight.detach())
            self.conv1.bias.copy_(hf_encoder.conv1.bias.detach())
            self.conv2.weight.copy_(hf_encoder.conv2.weight.detach())
            self.conv2.bias.copy_(hf_encoder.conv2.bias.detach())
            copy_pos = min(self.embed_positions.num_embeddings, hf_encoder.embed_positions.weight.shape[0])
            self.embed_positions.weight[:copy_pos].copy_(hf_encoder.embed_positions.weight.detach()[:copy_pos])
            self.layer_norm.weight.copy_(hf_encoder.layer_norm.weight.detach())
            self.layer_norm.bias.copy_(hf_encoder.layer_norm.bias.detach())

            for dst, src in zip(self.layers, hf_encoder.layers):
                dst.self_attn_layer_norm.weight.copy_(src.self_attn_layer_norm.weight.detach())
                dst.self_attn_layer_norm.bias.copy_(src.self_attn_layer_norm.bias.detach())
                dst.q_proj.weight.copy_(src.self_attn.q_proj.weight.detach())
                dst.q_proj.bias.copy_(src.self_attn.q_proj.bias.detach())
                dst.k_proj.weight.copy_(src.self_attn.k_proj.weight.detach())
                dst.v_proj.weight.copy_(src.self_attn.v_proj.weight.detach())
                dst.v_proj.bias.copy_(src.self_attn.v_proj.bias.detach())
                dst.out_proj.weight.copy_(src.self_attn.out_proj.weight.detach())
                dst.out_proj.bias.copy_(src.self_attn.out_proj.bias.detach())

                dst.final_layer_norm.weight.copy_(src.final_layer_norm.weight.detach())
                dst.final_layer_norm.bias.copy_(src.final_layer_norm.bias.detach())
                dst.fc1.weight.copy_(src.fc1.weight.detach())
                dst.fc1.bias.copy_(src.fc1.bias.detach())
                dst.fc2.weight.copy_(src.fc2.weight.detach())
                dst.fc2.bias.copy_(src.fc2.bias.detach())

    def set_trainable_top_layers(self, num_unfrozen_top_layers: int = 0) -> tuple[int, int]:
        """Whisper 인코더 전체를 동결하거나 상위 `num_unfrozen_top_layers`개 층과 최종 LayerNorm만 미세조정 가능하게 설정합니다."""
        for p in self.parameters():
            p.requires_grad_(False)
        n_top = max(0, min(self.encoder_layers, int(num_unfrozen_top_layers)))
        if n_top > 0:
            for layer in self.layers[-n_top:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self.layer_norm.parameters():
                p.requires_grad_(True)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


class AudioFrameProjector(nn.Module):
    """Whisper 50Hz 연속 특징 4프레임(`4 * D_w`)을 12.5Hz EDarch 1프레임(`D_llm`)으로 정렬·투영하는 어댑터입니다."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        downsample_factor: int = WHISPER_ENC_FRAMES_PER_EDARCH_FRAME,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.downsample_factor = int(downsample_factor)
        stacked_dim = self.in_dim * self.downsample_factor
        hidden_dim = max(self.out_dim, min(stacked_dim, self.out_dim * 2))

        self.in_norm = RMSNormFP32(stacked_dim, eps=norm_eps)
        self.fc1 = nn.Linear(stacked_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, self.out_dim, bias=False)
        self.out_scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.bos_emb = nn.Parameter(torch.zeros(1, 1, self.out_dim))

        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.bos_emb, mean=0.0, std=0.01)

    def forward(self, enc_feats_50hz: torch.Tensor) -> torch.Tensor:
        """50Hz 특징 `[B, T_50, D_w]`를 4프레임 결합 후 12.5Hz LLM 공간 `[B, T_12_5, D_llm]`으로 변환합니다."""
        bsz, t_50, d_w = enc_feats_50hz.shape
        k = self.downsample_factor
        rem = t_50 % k
        if rem != 0:
            enc_feats_50hz = F.pad(enc_feats_50hz, (0, 0, 0, k - rem))
            t_50 += k - rem
        t_out = t_50 // k
        stacked = enc_feats_50hz.reshape(bsz, t_out, k * d_w)
        h = F.silu(self.fc1(self.in_norm(stacked)))
        out = self.fc2(h)
        return out * self.out_scale.to(dtype=out.dtype)


def inspect_hf_whisper_config(model_id: str) -> dict[str, int]:
    """HuggingFace Whisper 모델 설정에서 인코더 차원·층수·헤드수·Mel 채널 수를 조회합니다."""
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError(
            "Whisper 인코더 설정을 조회하려면 `transformers` 패키지가 필요합니다: pip install transformers>=4.46.0"
        ) from exc

    cfg = AutoConfig.from_pretrained(str(model_id))
    return {
        "num_mel_bins": int(getattr(cfg, "num_mel_bins", 80)),
        "d_model": int(getattr(cfg, "d_model", 768)),
        "encoder_layers": int(getattr(cfg, "encoder_layers", 12)),
        "encoder_attention_heads": int(getattr(cfg, "encoder_attention_heads", 12)),
        "encoder_ffn_dim": int(getattr(cfg, "encoder_ffn_dim", 3072)),
        "max_source_positions": int(getattr(cfg, "max_source_positions", 1500)),
    }


def load_block_causal_whisper_encoder(
    model_id: str = "openai/whisper-small",
    chunk_frames_12_5hz: int = 4,
    torch_dtype: Optional[torch.dtype] = None,
) -> BlockCausalWhisperEncoder:
    """HuggingFace 사전학습 Whisper 인코더를 `BlockCausalWhisperEncoder`로 로드합니다."""
    try:
        from transformers import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "사전학습 Whisper 인코더를 로드하려면 `transformers` 패키지가 필요합니다: pip install transformers>=4.46.0"
        ) from exc

    print(f"[Audio Encoder] 사전학습 Whisper 인코더 로드 중: {model_id} (chunk={chunk_frames_12_5hz}f = {chunk_frames_12_5hz * 80}ms)")
    load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if torch_dtype is not None:
        load_kwargs["dtype"] = torch_dtype
    try:
        hf_whisper = WhisperModel.from_pretrained(str(model_id), **load_kwargs)
    except TypeError:
        if "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        hf_whisper = WhisperModel.from_pretrained(str(model_id), **load_kwargs)

    w_cfg = hf_whisper.config
    encoder = BlockCausalWhisperEncoder(
        num_mel_bins=int(getattr(w_cfg, "num_mel_bins", 80)),
        d_model=int(getattr(w_cfg, "d_model", 768)),
        encoder_layers=int(getattr(w_cfg, "encoder_layers", 12)),
        encoder_attention_heads=int(getattr(w_cfg, "encoder_attention_heads", 12)),
        encoder_ffn_dim=int(getattr(w_cfg, "encoder_ffn_dim", 3072)),
        max_source_positions=int(getattr(w_cfg, "max_source_positions", 1500)),
        chunk_frames_12_5hz=chunk_frames_12_5hz,
    )
    encoder.load_weights_from_hf_whisper_encoder(hf_whisper.encoder)
    del hf_whisper
    n_params = sum(p.numel() for p in encoder.parameters())
    print(
        f"[Audio Encoder] 이식 완료: {model_id} "
        f"(d_model={encoder.d_model}, layers={encoder.encoder_layers}, "
        f"n_mels={encoder.num_mel_bins}, params={n_params / 1e6:.1f}M)"
    )
    return encoder


def init_target_audio_embs_from_mimi(
    model: nn.Module,
    mimi_model_id: str = "kyutai/mimi",
    target_std: Optional[float] = None,
) -> int:
    """`kyutai/mimi`의 사전학습 Semantic/Acoustic 코드북 벡터를 직교 투영하여 `model.audio_embs[:Q]`를 초기화합니다."""
    try:
        from transformers import MimiModel
    except ImportError as exc:
        raise RuntimeError(
            "Mimi 코드북 초기화를 위해 `transformers` 패키지가 필요합니다: pip install transformers>=4.46.0"
        ) from exc

    cfg = getattr(model, "cfg")
    q_tgt = int(cfg.dep_q)
    audio_embs = getattr(model, "audio_embs")
    mimi = MimiModel.from_pretrained(str(mimi_model_id))
    q_mod = getattr(mimi, "quantizer", None)
    if q_mod is None:
        del mimi
        return 0

    codebook_mats: list[torch.Tensor] = []

    def _extract_rvq_codebooks(rvq: nn.Module) -> None:
        out_proj = getattr(rvq, "output_proj", None)
        layers = getattr(rvq, "layers", [])
        for vq_layer in layers:
            cb = getattr(vq_layer, "codebook", None)
            if cb is None:
                continue
            embed = getattr(cb, "embed", None)
            if embed is None and hasattr(cb, "embed_sum") and hasattr(cb, "cluster_usage"):
                usage = cb.cluster_usage.float().clamp_min(1e-5).unsqueeze(-1)
                embed = cb.embed_sum.float() / usage
            if embed is None:
                continue
            vec = embed.detach().float()  # [card, vq_dim]
            if out_proj is not None and hasattr(out_proj, "weight"):
                w_proj = out_proj.weight.detach().float()
                if w_proj.ndim == 3 and w_proj.shape[-1] == 1:
                    w_proj = w_proj.squeeze(-1)  # [latent_dim, vq_dim]
                vec = torch.matmul(vec, w_proj.t())  # [card, latent_dim]
            codebook_mats.append(vec)

    sem_rvq = getattr(q_mod, "semantic_residual_vector_quantizer", None)
    ac_rvq = getattr(q_mod, "acoustic_residual_vector_quantizer", None)
    if sem_rvq is not None:
        _extract_rvq_codebooks(sem_rvq)
    if ac_rvq is not None:
        _extract_rvq_codebooks(ac_rvq)
    del mimi

    if not codebook_mats:
        return 0

    dim = int(cfg.dim)
    scale_std = target_std if target_std is not None else (0.015 / math.sqrt(max(1, q_tgt)))
    initialized = 0
    with torch.no_grad():
        for q_idx in range(min(q_tgt, len(codebook_mats))):
            src_mat = codebook_mats[q_idx]  # [card, d_mimi]
            card = min(int(src_mat.shape[0]), int(cfg.audio_card))
            d_mimi = int(src_mat.shape[1])
            # 직교 투영 행렬로 Mimi 코드북 간 기하적(코사인) 거리 구조 보존
            rand_proj = torch.empty(d_mimi, dim, dtype=torch.float32)
            nn.init.orthogonal_(rand_proj)
            proj = torch.matmul(src_mat[:card], rand_proj)  # [card, dim]
            proj = proj - proj.mean(dim=0, keepdim=True)
            cur_std = float(proj.std().item())
            if cur_std > 1e-6:
                proj = proj * (scale_std / cur_std)
            dst_w = audio_embs[q_idx].emb.weight
            dst_w[:card].copy_(proj.to(device=dst_w.device, dtype=dst_w.dtype))
            initialized += 1

    print(
        f"[Mimi Codebook Init] {mimi_model_id} 사전학습 코드북 벡터로 "
        f"타깃 audio_embs 0..{initialized - 1} ({initialized}개) 초기화 완료"
    )
    return initialized
