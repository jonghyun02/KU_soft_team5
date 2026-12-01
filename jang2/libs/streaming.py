"""실시간 스트리밍 동시통역 생성기, 추론 실행 루프 및 코어 아키텍처 검증 모듈."""

from __future__ import annotations

import argparse
import math
from typing import Optional

import torch
import torch.nn.functional as F
import torchaudio

from libs.audio_encoder import (
    WHISPER_MEL_FRAMES_PER_EDARCH_FRAME,
    WhisperLayerKVCache,
    extract_whisper_log_mel,
)
from libs.codec import load_mono_wav_24k, resolve_inference_codec
from libs.config import (
    DEFAULT_MIMI_MODEL,
    DEFAULT_PRETRAINED_LLM,
    DEFAULT_SRC_AUDIO_ENCODER,
    EDarchConfig,
)
from libs.env import setup_device
from libs.model import EDarchModel
from libs.optim import resolve_amp_context
from libs.tokenizer import load_korean_tokenizer


def sample_top_k(
    logits: torch.Tensor, temperature: float = 0.8, top_k: int = 250
) -> torch.Tensor:
    """온도 스케일링과 Top-k 필터링을 적용하여 다음 토큰 ID를 다항 분포에서 샘플링합니다."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0 < top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        min_keep = top_vals[..., -1:].expand_as(scaled)
        scaled = torch.where(
            scaled < min_keep, torch.full_like(scaled, float("-inf")), scaled
        )
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(
        probs.shape[:-1]
    )


class EDarchStreamingGenerator:
    """Block-Causal Whisper KV 캐시와 타깃 링 버퍼를 유지하며 80ms 단위로 실시간 동시통역을 수행하는 생성기입니다."""

    def __init__(
        self,
        model: EDarchModel,
        batch_size: int = 1,
        cfg_coef: float = 3.0,
        temp_audio: float = 0.8,
        temp_text: float = 0.4,
        top_k_audio: int = 250,
        top_k_text: int = 50,
        sim_bin: Optional[int] = None,
    ):
        """모델, 배치 크기, CFG 계수, 화자 유사도 구간, 샘플링 온도 및 Whisper·Temporal 캐시를 초기화합니다."""
        self.model = model
        self.cfg = model.cfg
        self.batch_size = batch_size
        self.cfg_coef = cfg_coef
        self.temp_audio = temp_audio
        self.temp_text = temp_text
        self.top_k_audio = top_k_audio
        self.top_k_text = top_k_text

        device = next(model.parameters()).device
        self.device = device
        self.delays_list: list[int] = list(self.cfg.delays)
        self.delays_tensor = torch.tensor(
            self.delays_list, dtype=torch.long, device=device
        )
        self.max_delay = max(self.delays_list)
        self.ring_len = self.max_delay * 2 + 3

        self.ring_cache = torch.full(
            (batch_size, self.cfg.total_streams, self.ring_len),
            self.cfg.ungenerated_token_id,
            dtype=torch.long,
            device=device,
        )
        self.initial_tokens = model.get_initial_tokens(batch_size, device)
        self.step_offset = 0

        use_cfg = self.cfg_coef != 1.0
        self.temporal_kv = model.temporal_transformer.init_kv_caches()
        self._whisper_kv: list[WhisperLayerKVCache] = (
            model.src_audio_encoder.init_kv_caches()
        )
        self._whisper_left_mel: Optional[torch.Tensor] = None
        ref_dtype = next(model.parameters()).dtype
        self._src_emb_ring = torch.zeros(
            (batch_size, self.ring_len, self.cfg.dim),
            dtype=ref_dtype,
            device=device,
        )

        resolved_sim_bin = (
            self.cfg.num_speaker_sim_bins - 1
            if sim_bin is None
            else max(0, min(self.cfg.num_speaker_sim_bins - 1, int(sim_bin)))
        )
        self.sim_bin = resolved_sim_bin
        cond_bins = torch.full(
            (batch_size,), resolved_sim_bin, dtype=torch.long, device=device
        )
        if use_cfg:
            null_bins = torch.full(
                (batch_size,),
                model.speaker_cond.null_idx,
                dtype=torch.long,
                device=device,
            )
            all_bins = torch.cat([cond_bins, null_bins], dim=0)
        else:
            all_bins = cond_bins
        with torch.no_grad():
            self.cond_emb = model.speaker_cond(all_bins).detach()

    def reset(self) -> None:
        """순환 버퍼, 스텝 카운터 및 Temporal·Whisper KV 캐시를 초기 상태로 리셋합니다."""
        self.ring_cache.fill_(self.cfg.ungenerated_token_id)
        self.step_offset = 0
        self.temporal_kv = self.model.temporal_transformer.init_kv_caches()
        self._whisper_kv = self.model.src_audio_encoder.init_kv_caches()
        self._whisper_left_mel = None
        self._src_emb_ring.zero_()

    @torch.no_grad()
    def encode_mel_chunk_to_embs(self, mel_chunk: torch.Tensor) -> torch.Tensor:
        """Whisper Mel 청크 `[B, n_mels, 8*C]`를 KV 캐시 기반 Block-Causal 인코더와 Projector로 `[B, C, D]` 임베딩으로 변환합니다."""
        ref_param = next(self.model.src_audio_encoder.parameters())
        mel_in = mel_chunk.to(device=ref_param.device, dtype=ref_param.dtype)
        enc_50, self._whisper_kv = self.model.src_audio_encoder.encode_streaming_chunk(
            mel_in,
            kv_caches=self._whisper_kv,
            left_mel_context=self._whisper_left_mel,
        )
        # 다음 청크의 conv1/conv2 좌측 경계 정합성을 위해 직전 2개 Mel 프레임(20ms) 보관
        if mel_in.shape[-1] >= 2:
            self._whisper_left_mel = mel_in[:, :, -2:].detach()
        else:
            self._whisper_left_mel = mel_in.detach()
        return self.model.src_audio_projector(enc_50)

    @torch.no_grad()
    def step_chunk(
        self,
        source_mel_chunk: torch.Tensor,
        suppress_eos: Optional[bool] = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """영어 Whisper Mel 청크 `[B, n_mels, 8*C]`를 일괄 인코딩한 뒤 `C`개 프레임 스텝을 순차 실행합니다."""
        if source_mel_chunk.ndim != 3:
            raise ValueError(
                f"source_mel_chunk는 3D [B, n_mels, mel_T]여야 합니다: {tuple(source_mel_chunk.shape)}"
            )
        mel_t = int(source_mel_chunk.shape[-1])
        c_frames = max(1, mel_t // WHISPER_MEL_FRAMES_PER_EDARCH_FRAME)
        chunk_embs = self.encode_mel_chunk_to_embs(source_mel_chunk)
        if chunk_embs.shape[1] < c_frames:
            chunk_embs = F.pad(chunk_embs, (0, 0, 0, c_frames - chunk_embs.shape[1]))
        else:
            chunk_embs = chunk_embs[:, :c_frames, :]

        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(c_frames):
            out = self.step(
                suppress_eos=suppress_eos,
                source_audio_emb=chunk_embs[:, i : i + 1, :],
            )
            if out is not None:
                outputs.append(out)
        return outputs

    @torch.no_grad()
    def step(
        self,
        source_mel_frame: Optional[torch.Tensor] = None,
        suppress_eos: Optional[bool] = None,
        source_audio_emb: Optional[torch.Tensor] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """영어 소스 1프레임(Whisper Mel `[B, n_mels, 8]` 또는 투영 임베딩 `[B, 1, D]`)을 입력받아 한국어 텍스트·오디오를 생성합니다."""
        emb_to_store = source_audio_emb
        if emb_to_store is None:
            if source_mel_frame is None:
                raise ValueError("source_mel_frame 또는 source_audio_emb 중 하나는 반드시 제공되어야 합니다.")
            if source_mel_frame.shape[0] != self.batch_size:
                raise ValueError(
                    f"예상 배치 크기 {self.batch_size}, 실제 {tuple(source_mel_frame.shape)}"
                )
            emb_to_store = self.encode_mel_chunk_to_embs(source_mel_frame)[:, :1, :]
        elif emb_to_store.shape[0] != self.batch_size:
            raise ValueError(
                f"예상 배치 크기 {self.batch_size}, 실제 {tuple(emb_to_store.shape)}"
            )

        was_training = self.model.training
        if was_training:
            self.model.eval()

        try:
            read_pos = self.step_offset % self.ring_len
            cur_in = self.ring_cache[:, :, read_pos : read_pos + 1].clone()
            is_init = self.step_offset <= self.delays_tensor.view(1, -1, 1)
            cur_in = torch.where(is_init, self.initial_tokens, cur_in)

            w_emb_pos = (self.step_offset + 1) % self.ring_len
            self._src_emb_ring[:, w_emb_pos, :] = emb_to_store[:, 0, :].to(
                dtype=self._src_emb_ring.dtype
            )
            if self.step_offset == 0:
                cur_src_emb = self.model.src_audio_projector.bos_emb.expand(
                    self.batch_size, 1, -1
                ).to(device=self.device, dtype=self._src_emb_ring.dtype)
            else:
                cur_src_emb = self._src_emb_ring[:, read_pos : read_pos + 1, :]

            use_cfg = self.cfg_coef != 1.0
            if use_cfg:
                cur_src_emb = cur_src_emb.repeat(2, 1, 1)
                temporal_in = cur_in.repeat(2, 1, 1)
            else:
                temporal_in = cur_in

            z_t, text_logits = self.model.forward_temporal(
                temporal_in,
                cond_emb=self.cond_emb,
                kv_caches=self.temporal_kv,
                src_audio_emb=cur_src_emb,
            )
            t_logits_step = text_logits[:, 0, 0, :].float()
            if use_cfg:
                t_cond, t_uncond = t_logits_step.chunk(2, dim=0)
                t_logits_step = t_uncond + self.cfg_coef * (t_cond - t_uncond)

            do_suppress_eos = (
                self.model._suppress_early_eos if suppress_eos is None else suppress_eos
            )
            if do_suppress_eos:
                t_logits_step = t_logits_step.clone()
                t_logits_step[:, self.cfg.text_eos_id] = float("-inf")

            sampled_text = sample_top_k(
                t_logits_step, temperature=self.temp_text, top_k=self.top_k_text
            )

            dep_kv = self.model.depformer.init_kv_caches()
            prev_tok = sampled_text
            sampled_audio_list: list[torch.Tensor] = []
            for cb in range(self.cfg.dep_q):
                dep_tok_in = prev_tok.repeat(2) if use_cfg else prev_tok
                a_logits = self.model.forward_depformer_single_step(
                    cb_index=cb,
                    prev_token=dep_tok_in,
                    z_t_step=z_t,
                    dep_kv_caches=dep_kv,
                ).float()
                if use_cfg:
                    a_cond, a_uncond = a_logits.chunk(2, dim=0)
                    a_logits = a_uncond + self.cfg_coef * (a_cond - a_uncond)

                next_audio_tok = sample_top_k(
                    a_logits, temperature=self.temp_audio, top_k=self.top_k_audio
                )
                sampled_audio_list.append(next_audio_tok)
                prev_tok = next_audio_tok

            sampled_audio = torch.stack(sampled_audio_list, dim=1)

            self.step_offset += 1
            next_pos = self.step_offset % self.ring_len
            self.ring_cache[:, 0, next_pos] = sampled_text
            self.ring_cache[:, 1 : 1 + self.cfg.dep_q, next_pos] = sampled_audio

            if self.step_offset <= self.max_delay:
                return None

            emit_base = self.step_offset - self.max_delay
            text_emit_pos = (emit_base + self.delays_list[0]) % self.ring_len
            aligned_text = self.ring_cache[:, 0, text_emit_pos].unsqueeze(-1)
            aligned_audio = torch.stack(
                [
                    self.ring_cache[
                        :, 1 + cb, (emit_base + self.delays_list[1 + cb]) % self.ring_len
                    ]
                    for cb in range(self.cfg.dep_q)
                ],
                dim=1,
            ).unsqueeze(-1)
            return aligned_text, aligned_audio
        finally:
            if was_training:
                self.model.train()


def run_streaming_inference(args: argparse.Namespace) -> None:
    """학습된 EDarch 체크포인트와 Mimi 디코더를 로드해 실시간 영어→한국어 스트리밍 통역 추론을 실행합니다."""
    device = setup_device(cpu_only=args.cpu, seed=args.seed, tag="Infer")

    if args.checkpoint is None or not args.checkpoint.exists():
        raise FileNotFoundError(
            f"추론할 체크포인트 파일을 찾을 수 없습니다: {args.checkpoint} "
            "(먼저 train.py 또는 sampling_train.py로 모델을 학습해 주세요.)"
        )

    print(f"[Infer] 체크포인트 로드 중(CPU): {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = EDarchConfig.from_dict(ckpt["config"])
    model = EDarchModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()

    raw_cfg_coef = getattr(args, "cfg_coef", None)
    if raw_cfg_coef is not None:
        resolved_cfg_coef = float(raw_cfg_coef)
    elif ckpt.get("stage") == "grpo_stage2":
        resolved_cfg_coef = float(ckpt.get("rollout_cfg_coef", 1.0))
    else:
        resolved_cfg_coef = 3.0

    raw_sim_bin = getattr(args, "sim_bin", None)
    if raw_sim_bin is not None:
        resolved_sim_bin: Optional[int] = int(raw_sim_bin)
    elif ckpt.get("default_sim_bin") is not None:
        resolved_sim_bin = int(ckpt["default_sim_bin"])
    else:
        resolved_sim_bin = None
    del ckpt

    # 타깃 한국어 오디오 코드북 복원 전용으로만 사전학습 Mimi 코덱 로드 (영어 입력은 Whisper Mel 직접 추출)
    codec = resolve_inference_codec(
        cfg=cfg, device=device, mimi_model_id=args.mimi_model
    )

    tok_source = args.sp_model if args.sp_model is not None else cfg.pretrained_llm_name
    sp_proc = load_korean_tokenizer(
        tok_source,
        vocab_size=cfg.text_card,
        eos_id=cfg.text_eos_id,
        pad_id=cfg.text_pad_id,
    )
    if sp_proc.eos_id() != cfg.text_eos_id or sp_proc.pad_id() != cfg.text_pad_id:
        print(
            f"[Infer] WARNING: 토크나이저 특수 토큰(eos={sp_proc.eos_id()}, pad={sp_proc.pad_id()})이 "
            f"모델 설정(eos={cfg.text_eos_id}, pad={cfg.text_pad_id})과 다릅니다."
        )

    hop_length = int(round(cfg.sample_rate / cfg.frame_rate))
    if args.input_wav is None or not args.input_wav.exists():
        raise FileNotFoundError(f"입력 영어 WAV 파일을 찾을 수 없습니다: {args.input_wav}")
    wav = load_mono_wav_24k(
        args.input_wav, target_sr=cfg.sample_rate, keep_channel_dim=True
    )
    src_wav = wav.unsqueeze(0).to(device)
    print(
        f"[Infer] 입력 WAV 로드 완료: {args.input_wav} "
        f"({src_wav.shape[-1] / cfg.sample_rate:.2f}초)"
    )

    if src_wav.shape[-1] == 0:
        raise ValueError("입력 오디오의 길이가 0 샘플입니다.")

    num_frames = max(1, math.ceil(src_wav.shape[-1] / hop_length))
    src_mel_full = extract_whisper_log_mel(
        src_wav.squeeze(1),
        orig_sr=cfg.sample_rate,
        n_mels=cfg.src_audio_num_mels,
        target_edarch_frames=num_frames,
    ).to(device)
    sil_mel_unit = extract_whisper_log_mel(
        torch.zeros(1, hop_length, device=device, dtype=torch.float32),
        orig_sr=cfg.sample_rate,
        n_mels=cfg.src_audio_num_mels,
        target_edarch_frames=1,
    ).to(device)

    streamer = EDarchStreamingGenerator(
        model,
        batch_size=1,
        cfg_coef=resolved_cfg_coef,
        temp_audio=args.temp_audio,
        temp_text=args.temp_text,
        top_k_audio=args.top_k_audio,
        top_k_text=args.top_k_text,
        sim_bin=resolved_sim_bin,
    )

    emitted_texts: list[int] = []
    emitted_audio_frames: list[torch.Tensor] = []

    amp = resolve_amp_context(device=device, no_amp=args.no_amp)
    max_tail_frames = max(1, int(args.max_tail_sec * cfg.frame_rate)) + streamer.max_delay
    eos_tail_frames = max(0, int(getattr(args, "eos_tail_frames", 2)))
    eos_reached = False
    remaining_after_eos = 0

    chunk_f = max(1, cfg.src_audio_chunk_frames)
    for t in range(0, num_frames, chunk_f):
        t_end = min(num_frames, t + chunk_f)
        mel_chunk = src_mel_full[
            :,
            :,
            t * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME : t_end * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME,
        ]
        with torch.amp.autocast(
            device_type=device.type, dtype=amp.dtype, enabled=amp.enabled
        ):
            step_outs = streamer.step_chunk(mel_chunk, suppress_eos=True)
        for t_tok, a_tok in step_outs:
            emitted_texts.append(int(t_tok[0, 0].item()))
            emitted_audio_frames.append(a_tok)

    for _ in range(max_tail_frames):
        with torch.amp.autocast(
            device_type=device.type, dtype=amp.dtype, enabled=amp.enabled
        ):
            step_out = streamer.step(sil_mel_unit, suppress_eos=False)
        if step_out is not None:
            t_tok, a_tok = step_out
            emitted_audio_frames.append(a_tok)
            if not eos_reached:
                tok_id = int(t_tok[0, 0].item())
                emitted_texts.append(tok_id)
                if tok_id == cfg.text_eos_id:
                    eos_reached = True
                    remaining_after_eos = eos_tail_frames
                    if remaining_after_eos <= 0:
                        break
            else:
                remaining_after_eos -= 1
                if remaining_after_eos <= 0:
                    break

    pred_audio_codes = torch.cat(emitted_audio_frames, dim=-1)
    with torch.no_grad():
        out_wav = codec.decode(pred_audio_codes).squeeze(0).float().cpu()

    args.output_wav.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(args.output_wav), out_wav, sample_rate=cfg.sample_rate)

    non_pad_tokens = [tid for tid in emitted_texts if tid != cfg.text_pad_id]
    stop_reason = "EOS 감지" if eos_reached else f"최대 꼬리 길이({args.max_tail_sec}s) 도달"
    print(
        f"[Done] 스트리밍 추론 완료 "
        f"(텍스트={len(emitted_texts)}프레임, 오디오={len(emitted_audio_frames)}프레임, "
        f"청크={chunk_f * 80}ms, CFG={resolved_cfg_coef}, sim_bin={streamer.sim_bin}, 종료={stop_reason})"
    )
    print(f"  - 전체 Inner Monologue 토큰 (앞 30개): {emitted_texts[:30]}")
    print(f"  - 비-PAD 토큰 수: {len(non_pad_tokens)} / {len(emitted_texts)}")
    piece_size = sp_proc.GetPieceSize()
    decode_ids = [
        tid
        for tid in emitted_texts
        if tid not in (cfg.text_pad_id, cfg.text_eos_id) and 0 <= tid < piece_size
    ]
    decoded_text = sp_proc.DecodeIds(decode_ids)
    print(f"  - 디코딩된 한국어 번역: {decoded_text}")
    print(
        f"  - 출력 WAV 저장 완료: {args.output_wav} "
        f"(길이: {out_wav.shape[-1] / cfg.sample_rate:.2f}초)"
    )


def run_bottom_up_verification(
    num_codebooks: int = 8,
    verify_pretrained: bool = False,
    llm_backbone: str = DEFAULT_PRETRAINED_LLM,
    src_audio_encoder: str = DEFAULT_SRC_AUDIO_ENCODER,
    init_mimi_codebooks: str = DEFAULT_MIMI_MODEL,
) -> None:
    """Whisper + Qwen2.5 + Depformer 통합 아키텍처의 순전파·2단계 학습·청크 스트리밍 무결성을 검증합니다."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    model_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )

    cfg = EDarchConfig(
        num_codebooks_per_stream=num_codebooks,
        depformer_weights_schedule=list(range(num_codebooks)),
        dim=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_layers=2,
        dim_feedforward=256,
        qkv_bias=True,
        depformer_dim=64,
        depformer_num_layers=2,
        depformer_num_heads=4,
        depformer_dim_feedforward=128,
        text_card=256,
        text_eos_id=2,
        text_pad_id=3,
        src_audio_encoder_dim=96,
        src_audio_encoder_layers=2,
        src_audio_encoder_heads=4,
        src_audio_encoder_ffn_dim=192,
        src_audio_num_mels=80,
        src_audio_chunk_frames=4,
    )
    model = EDarchModel(cfg).to(device=device, dtype=model_dtype)
    model.set_gradient_checkpointing(True)

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[1] 통합 EDarchModel(Whisper+GQA-LLM+Depformer, Q={num_codebooks}) 초기화 완료 "
        f"(Device: {device}, dtype: {model_dtype}, 파라미터: {total_params:,})"
    )

    batch_size = 1
    num_frames = 12
    hop_length = int(round(cfg.sample_rate / cfg.frame_rate))
    src_wav = torch.randn(batch_size, num_frames * hop_length, device=device) * 0.1
    src_mel = extract_whisper_log_mel(
        src_wav,
        orig_sr=cfg.sample_rate,
        n_mels=cfg.src_audio_num_mels,
        target_edarch_frames=num_frames,
    ).to(device)
    print(f"[2] Whisper Log-Mel 추출 완료: 파형 {tuple(src_wav.shape)} -> Mel {tuple(src_mel.shape)}")

    tgt_text = torch.randint(4, cfg.text_card, (batch_size, 1, num_frames), device=device)
    tgt_text[:, :, :3] = cfg.text_pad_id
    tgt_audio = torch.randint(0, cfg.audio_card, (batch_size, cfg.dep_q, num_frames), device=device)
    codes = torch.cat([tgt_text, tgt_audio], dim=1)
    sim_bins = torch.tensor([4], device=device)

    model.train()
    tr_1a, tot_p = model.set_training_stage_freeze(freeze_llm=True, unfreeze_audio_encoder_layers=0)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=model_dtype, enabled=use_cuda):
        loss_1a, m_1a = model.compute_loss(codes, speaker_sim_bins=sim_bins, src_mel=src_mel)
    loss_1a.backward()
    optimizer.step()

    tr_1b, _ = model.set_training_stage_freeze(freeze_llm=False, unfreeze_audio_encoder_layers=1)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=model_dtype, enabled=use_cuda):
        loss_1b, m_1b = model.compute_loss(codes, speaker_sim_bins=sim_bins, src_mel=src_mel)
    loss_1b.backward()
    optimizer.step()
    print(
        f"[3] 2단계 역전파 검증 완료: "
        f"Stage1a({tr_1a:,}/{tot_p:,} params, loss={m_1a['loss']:.4f}) -> "
        f"Stage1b({tr_1b:,}/{tot_p:,} params, loss={m_1b['loss']:.4f})"
    )

    model.eval()
    streamer = EDarchStreamingGenerator(model, batch_size=1, cfg_coef=2.0)
    emitted_texts: list[int] = []
    emitted_audio_frames: list[torch.Tensor] = []

    chunk_f = cfg.src_audio_chunk_frames
    for t in range(0, num_frames, chunk_f):
        t_end = min(num_frames, t + chunk_f)
        mel_chunk = src_mel[
            :,
            :,
            t * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME : t_end * WHISPER_MEL_FRAMES_PER_EDARCH_FRAME,
        ]
        with torch.amp.autocast(device_type=device.type, dtype=model_dtype, enabled=use_cuda):
            for t_tok, a_tok in streamer.step_chunk(mel_chunk, suppress_eos=True):
                emitted_texts.append(int(t_tok[0, 0].item()))
                emitted_audio_frames.append(a_tok)

    sil_mel = torch.full(
        (1, cfg.src_audio_num_mels, WHISPER_MEL_FRAMES_PER_EDARCH_FRAME),
        -1.0,
        dtype=torch.float32,
        device=device,
    )
    for _ in range(streamer.max_delay):
        with torch.amp.autocast(device_type=device.type, dtype=model_dtype, enabled=use_cuda):
            step_out = streamer.step(sil_mel, suppress_eos=False)
        if step_out is not None:
            emitted_texts.append(int(step_out[0][0, 0].item()))
            emitted_audio_frames.append(step_out[1])

    pred_audio_codes = torch.cat(emitted_audio_frames, dim=-1)
    print(
        f"[4] Block-Causal 청크 스트리밍 검증 완료 (CFG=2.0, chunk={chunk_f * 80}ms): "
        f"텍스트={len(emitted_texts)}프레임, 타깃 오디오 코드={tuple(pred_audio_codes.shape)}"
    )

    if verify_pretrained:
        from libs.llm_backbone import load_edarch_pretrained

        print(
            f"\n[5] 실제 풀 사전학습 하이브리드 이식 검증: "
            f"LLM={llm_backbone} + Whisper={src_audio_encoder} + Mimi={init_mimi_codebooks}"
        )
        pt_model, pt_tok = load_edarch_pretrained(
            llm_model_id=llm_backbone,
            whisper_model_id=src_audio_encoder,
            mimi_model_id=init_mimi_codebooks,
            num_codebooks_per_stream=num_codebooks,
        )
        print(
            f"[OK] 풀 사전학습 하이브리드 이식 완료: dim={pt_model.cfg.dim}, vocab={pt_tok.GetPieceSize()}, "
            f"whisper_mels={pt_model.cfg.src_audio_num_mels}, eos={pt_tok.eos_id()}, pad={pt_tok.pad_id()}"
        )
