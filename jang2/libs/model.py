"""EDarch 핵심 멀티스트림 동시통역 모델(Block-Causal Whisper + 사전학습 LLM Temporal + Depformer) 모듈."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.audio_encoder import (
    AudioFrameProjector,
    BlockCausalWhisperEncoder,
)
from libs.config import EDarchConfig
from libs.layers import (
    LayerKVCache,
    LowRankScaledEmbedding,
    RMSNormFP32,
    SpeakerSimilarityConditioner,
    StreamingTransformerStack,
    delay_sequence,
    undelay_sequence,
)


@dataclass
class EDarchForwardOutput:
    """지연 복원된 한국어 텍스트·오디오 로짓과 유효 프레임 마스크를 담는 순전파 결과 데이터클래스입니다."""

    text_logits: torch.Tensor
    text_mask: torch.Tensor
    audio_logits: torch.Tensor
    audio_mask: torch.Tensor


@dataclass
class EDarchSequenceLogProbs:
    """강화학습 정책 평가를 위해 추출된 시퀀스별 텍스트·오디오 토큰 로그 확률과 마스크입니다."""

    text_log_probs: torch.Tensor
    text_mask: torch.Tensor
    audio_log_probs: torch.Tensor
    audio_mask: torch.Tensor


def _mask_logits_top_k_with_targets(
    logits: torch.Tensor,
    top_k: int,
    safe_targets: torch.Tensor,
) -> torch.Tensor:
    """Top-k 필터링을 적용하되 샘플링된 타깃 인덱스는 보존하여 수치적으로 안전한 분포를 구성합니다."""
    vocab_dim = logits.shape[-1]
    if top_k <= 0 or top_k >= vocab_dim:
        return logits
    top_vals, _ = torch.topk(logits, k=top_k, dim=-1)
    min_keep = top_vals[..., -1:]
    target_idx = safe_targets.unsqueeze(-1)
    target_vals = logits.gather(dim=-1, index=target_idx)
    masked = logits.masked_fill(logits < min_keep, float("-inf"))
    return masked.scatter(dim=-1, index=target_idx, src=target_vals)


class EDarchModel(nn.Module):
    """Block-Causal Whisper 인코더, 사전학습 영·한 LLM(Temporal) 및 Depformer를 결합한 실시간 동시통역 신경망입니다."""

    def __init__(self, cfg: EDarchConfig):
        """설정에 따라 Whisper 소스 인코더·어댑터, 타깃 멀티스트림 임베딩, Temporal LLM 및 Depformer를 초기화합니다."""
        super().__init__()
        self.cfg = cfg
        self.train_dep_q = cfg.dep_q
        self._suppress_early_eos: bool = False

        # 귀: 사전학습 Block-Causal Whisper 인코더 + 50Hz->12.5Hz 어댑터
        self.src_audio_encoder = BlockCausalWhisperEncoder(
            num_mel_bins=cfg.src_audio_num_mels,
            d_model=cfg.src_audio_encoder_dim,
            encoder_layers=cfg.src_audio_encoder_layers,
            encoder_attention_heads=cfg.src_audio_encoder_heads,
            encoder_ffn_dim=cfg.src_audio_encoder_ffn_dim,
            max_source_positions=cfg.src_audio_max_source_positions,
            chunk_frames_12_5hz=cfg.src_audio_chunk_frames,
        )
        self.src_audio_projector = AudioFrameProjector(
            in_dim=cfg.src_audio_encoder_dim,
            out_dim=cfg.dim,
            norm_eps=cfg.norm_eps,
        )

        # 타깃 한국어 텍스트·오디오 임베딩 및 화자 유사도 조건화기
        self.text_emb = LowRankScaledEmbedding(
            cfg.text_card + 1, cfg.dim, zero_idx=cfg.zero_token_id
        )
        self.audio_embs = nn.ModuleList(
            [
                LowRankScaledEmbedding(
                    cfg.audio_card + 1, cfg.dim, zero_idx=cfg.zero_token_id
                )
                for _ in range(cfg.dep_q)
            ]
        )
        self.speaker_cond = SpeakerSimilarityConditioner(cfg.num_speaker_sim_bins, cfg.dim)

        # 뇌: 사전학습 영·한 LLM 기반 Temporal Transformer
        self.temporal_transformer = StreamingTransformerStack(
            num_layers=cfg.num_layers,
            dim=cfg.dim,
            num_heads=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            use_rope=True,
            rope_max_period=cfg.rope_max_period,
            max_context=cfg.context_frames,
            step_schedule=None,
            norm_eps=cfg.norm_eps,
            num_kv_heads=cfg.effective_num_kv_heads,
            head_dim=cfg.effective_head_dim,
            qkv_bias=cfg.qkv_bias,
            qk_norm=cfg.qk_norm,
        )
        self.out_norm = RMSNormFP32(cfg.dim, eps=cfg.norm_eps)
        self.text_linear = nn.Linear(cfg.dim, cfg.text_card, bias=False)

        # 입: 타깃 한국어 Mimi 오디오 코드북(0..Q-1) 생성용 Depformer
        self.dep_schedule = list(cfg.depformer_weights_schedule)
        num_proj_weights = max(self.dep_schedule) + 1
        self.depformer_in = nn.ModuleList(
            [
                nn.Linear(cfg.dim, cfg.depformer_dim, bias=False)
                for _ in range(num_proj_weights)
            ]
        )
        self.depformer_text_emb = LowRankScaledEmbedding(
            cfg.text_card + 1,
            cfg.depformer_dim,
            zero_idx=cfg.zero_token_id,
            low_rank=cfg.depformer_low_rank_emb,
        )
        self.depformer_audio_embs = nn.ModuleList(
            [
                LowRankScaledEmbedding(
                    cfg.audio_card + 1,
                    cfg.depformer_dim,
                    zero_idx=cfg.zero_token_id,
                    low_rank=cfg.depformer_low_rank_emb,
                )
                for _ in range(cfg.dep_q - 1)
            ]
        )
        self.depformer = StreamingTransformerStack(
            num_layers=cfg.depformer_num_layers,
            dim=cfg.depformer_dim,
            num_heads=cfg.depformer_num_heads,
            dim_feedforward=cfg.depformer_dim_feedforward,
            use_rope=False,
            max_context=None,
            step_schedule=self.dep_schedule,
            norm_eps=cfg.norm_eps,
        )
        self.depformer_linears = nn.ModuleList(
            [
                nn.Linear(cfg.depformer_dim, cfg.audio_card, bias=False)
                for _ in range(cfg.dep_q)
            ]
        )

    def get_initial_tokens(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """시퀀스 시작 시 타깃 텍스트·오디오 스트림(`1 + Q`)에 공급할 BOS 토큰 텐서를 생성합니다."""
        t_bos = torch.full(
            (batch_size, 1, 1), self.cfg.text_bos_id, dtype=torch.long, device=device
        )
        a_bos = torch.full(
            (batch_size, self.cfg.dep_q, 1),
            self.cfg.audio_bos_id,
            dtype=torch.long,
            device=device,
        )
        return torch.cat([t_bos, a_bos], dim=1)

    def apply_early_eos_suppression_(self, enabled: bool = True) -> None:
        """스트리밍 생성 시 기본 조기 EOS 억제 플래그를 설정합니다."""
        self._suppress_early_eos = enabled

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Temporal Transformer, Depformer 및 Whisper 소스 인코더에 Activation Checkpointing 활성 여부를 설정합니다."""
        self.temporal_transformer.gradient_checkpointing = enabled
        self.depformer.gradient_checkpointing = enabled
        self.src_audio_encoder.gradient_checkpointing = enabled

    def get_llm_backbone_param_ids(self, include_text_io: bool = True) -> set[int]:
        """사전학습 LLM 백본(Temporal Transformer·정규화·선택적 텍스트 임베딩/헤드) 파라미터 ID 집합을 반환합니다."""
        modules: list[nn.Module] = [self.temporal_transformer, self.out_norm]
        if include_text_io:
            modules.extend([self.text_emb, self.text_linear])
        return {id(p) for mod in modules for p in mod.parameters()}

    def get_audio_encoder_param_ids(self) -> set[int]:
        """사전학습 소스 오디오 인코더(Whisper) 파라미터 ID 집합을 반환합니다."""
        return {id(p) for p in self.src_audio_encoder.parameters()}

    def set_training_stage_freeze(
        self,
        freeze_llm: bool = False,
        unfreeze_audio_encoder_layers: int = 0,
        freeze_text_io: bool = False,
    ) -> tuple[int, int]:
        """2단계 학습 전략에 따라 LLM 백본 및 Whisper 인코더 동결/해제 상태를 일괄 설정하고 `(학습가능, 전체)` 파라미터 수를 반환합니다."""
        for p in self.parameters():
            p.requires_grad_(True)
        if freeze_llm:
            targets: list[nn.Module] = [self.temporal_transformer, self.out_norm]
            if freeze_text_io:
                targets.extend([self.text_emb, self.text_linear])
            for mod in targets:
                for p in mod.parameters():
                    p.requires_grad_(False)
        self.src_audio_encoder.set_trainable_top_layers(
            0 if freeze_llm else unfreeze_audio_encoder_layers
        )
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    def encode_source_mel(
        self,
        src_mel: torch.Tensor,
        target_frames: int,
    ) -> torch.Tensor:
        """소스 영어 Log-Mel `[B, n_mels, T_mel]`을 Block-Causal Whisper + Projector로 12.5Hz `[B, T, D]` 특징으로 인코딩합니다."""
        ref_param = next(self.src_audio_encoder.parameters())
        mel_in = src_mel.to(device=ref_param.device, dtype=ref_param.dtype)
        enc_50 = self.src_audio_encoder(mel_in, use_block_causal=True)
        proj = self.src_audio_projector(enc_50)
        t_proj = int(proj.shape[1])
        if t_proj > target_frames:
            proj = proj[:, :target_frames, :]
        elif t_proj < target_frames:
            proj = F.pad(proj, (0, 0, 0, target_frames - t_proj))
        return proj

    def _shift_source_emb_with_bos(self, raw_src_emb: torch.Tensor) -> torch.Tensor:
        """지연 입력 `delayed_with_bos[:, :, :-1]` 규격에 맞춰 소스 연속 특징을 1프레임 우측 시프트하고 앞에 BOS를 붙입니다."""
        bsz, seq_len, _ = raw_src_emb.shape
        bos = self.src_audio_projector.bos_emb.expand(bsz, 1, -1).to(
            device=raw_src_emb.device, dtype=raw_src_emb.dtype
        )
        if seq_len <= 1:
            return bos[:, :seq_len, :]
        return torch.cat([bos, raw_src_emb[:, :-1, :]], dim=1)

    def forward_temporal(
        self,
        seq_codes: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[LayerKVCache]] = None,
        src_audio_emb: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """타깃 텍스트·오디오 임베딩과 영어 Whisper 연속 특징을 합산해 Temporal LLM에 통과시켜 `z_t`와 텍스트 로짓을 계산합니다."""
        x = self.text_emb(seq_codes[:, 0, :])
        for q_idx in range(self.cfg.dep_q):
            x = x + self.audio_embs[q_idx](seq_codes[:, 1 + q_idx, :])
        if src_audio_emb is not None:
            x = x + src_audio_emb.to(dtype=x.dtype)
        if cond_emb is not None:
            x = x + cond_emb.to(dtype=x.dtype)

        z_t = self.temporal_transformer(x, kv_caches=kv_caches)
        z_t = self.out_norm(z_t)
        text_logits = self.text_linear(z_t).unsqueeze(1)
        return z_t, text_logits

    def forward_depformer_parallel(
        self, target_delayed_codes: torch.Tensor, z_t: torch.Tensor
    ) -> torch.Tensor:
        """학습 및 로그 확률 평가 시 모든 시간 프레임과 타깃 코드북 스텝을 병렬로 Depformer에 통과시킵니다."""
        bsz, _, seq_len = target_delayed_codes.shape
        ka = self.cfg.dep_q
        proj_cache: dict[int, torch.Tensor] = {}
        step_inputs = []
        for cb in range(ka):
            proj_idx = self.dep_schedule[cb]
            proj_z = proj_cache.get(proj_idx)
            if proj_z is None:
                proj_z = self.depformer_in[proj_idx](z_t)
                proj_cache[proj_idx] = proj_z
            if cb == 0:
                tok_emb = self.depformer_text_emb(target_delayed_codes[:, 0, :])
            else:
                tok_emb = self.depformer_audio_embs[cb - 1](
                    target_delayed_codes[:, cb, :]
                )
            step_inputs.append(proj_z + tok_emb)

        dep_in = torch.stack(step_inputs, dim=2).view(bsz * seq_len, ka, -1)
        dep_out = self.depformer(dep_in, kv_caches=None, step_idx=None)

        per_cb_logits = []
        for cb in range(ka):
            cb_logit = self.depformer_linears[cb](dep_out[:, cb, :]).view(
                bsz, seq_len, -1
            )
            per_cb_logits.append(cb_logit)
        return torch.stack(per_cb_logits, dim=1)

    def forward_depformer_single_step(
        self,
        cb_index: int,
        prev_token: torch.Tensor,
        z_t_step: torch.Tensor,
        dep_kv_caches: list[LayerKVCache],
    ) -> torch.Tensor:
        """스트리밍 추론 시 단일 시간 프레임 내에서 지정된 타깃 코드북 인덱스의 로짓을 순차 계산합니다."""
        proj_idx = self.dep_schedule[cb_index]
        h = self.depformer_in[proj_idx](z_t_step)
        tok_in = prev_token.unsqueeze(1)
        if cb_index == 0:
            h = h + self.depformer_text_emb(tok_in)
        else:
            h = h + self.depformer_audio_embs[cb_index - 1](tok_in)

        dep_out = self.depformer(h, kv_caches=dep_kv_caches, step_idx=cb_index)
        return self.depformer_linears[cb_index](dep_out[:, 0, :])

    def _forward_delayed(
        self,
        codes: torch.Tensor,
        src_mel: Optional[torch.Tensor] = None,
        speaker_sim_bins: Optional[torch.Tensor] = None,
        cfg_dropout_prob: float = 0.1,
        precomputed_src_emb: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """지연 공간(Delayed Space)에서 Whisper 인코더, Temporal LLM 및 병렬 Depformer 순전파를 수행합니다."""
        bsz, num_streams, seq_len = codes.shape
        if num_streams != self.cfg.total_streams:
            if num_streams == 1 + 2 * self.cfg.dep_q:
                codes = codes[:, : self.cfg.total_streams, :]
            else:
                raise ValueError(
                    f"입력 스트림 수({num_streams})가 설정값({self.cfg.total_streams})과 다릅니다."
                )

        initial = self.get_initial_tokens(bsz, codes.device)
        delayed = delay_sequence(
            self.cfg.delays, codes, initial, zero_token_id=self.cfg.zero_token_id
        )
        delayed_with_bos = torch.cat([initial, delayed], dim=2)

        cond_emb: Optional[torch.Tensor] = None
        if speaker_sim_bins is not None:
            bins = speaker_sim_bins.clone()
            if self.training and cfg_dropout_prob > 0.0:
                drop_mask = torch.rand(bsz, device=codes.device) < cfg_dropout_prob
                bins = torch.where(
                    drop_mask,
                    torch.full_like(bins, self.speaker_cond.null_idx),
                    bins,
                )
            cond_emb = self.speaker_cond(bins)

        raw_src = precomputed_src_emb
        if raw_src is None:
            if src_mel is None:
                raise ValueError(
                    "풀 사전학습 하이브리드 EDarchModel에는 영어 입력 src_mel 텐서가 필수입니다."
                )
            raw_src = self.encode_source_mel(src_mel, target_frames=seq_len)
        shifted_src_emb = self._shift_source_emb_with_bos(raw_src)

        z_t, delayed_text_logits = self.forward_temporal(
            delayed_with_bos[:, :, :-1],
            cond_emb=cond_emb,
            kv_caches=None,
            src_audio_emb=shifted_src_emb,
        )

        dep_target_inputs = delayed_with_bos[:, :, 1:]
        delayed_audio_logits = self.forward_depformer_parallel(dep_target_inputs, z_t)

        dep_step_valid = (
            (dep_target_inputs[:, : self.cfg.dep_q, :] != self.cfg.zero_token_id)
            .long()
            .cumprod(dim=1)
            .bool()
        )
        return delayed_text_logits, delayed_audio_logits, dep_target_inputs, dep_step_valid

    def forward(
        self,
        codes: torch.Tensor,
        src_mel: Optional[torch.Tensor] = None,
        speaker_sim_bins: Optional[torch.Tensor] = None,
        cfg_dropout_prob: float = 0.1,
    ) -> EDarchForwardOutput:
        """멀티스트림 입력과 영어 `src_mel`에 대해 지연 복원된 한국어 텍스트·오디오 로짓과 마스크를 반환합니다."""
        (
            delayed_text_logits,
            delayed_audio_logits,
            _,
            dep_step_valid,
        ) = self._forward_delayed(
            codes,
            src_mel=src_mel,
            speaker_sim_bins=speaker_sim_bins,
            cfg_dropout_prob=cfg_dropout_prob,
        )
        tgt_codes = codes[:, : self.cfg.total_streams, :]

        audio_delays = self.cfg.delays[1 : 1 + self.cfg.dep_q]
        audio_logits, audio_mask = undelay_sequence(audio_delays, delayed_audio_logits)
        undelayed_dep_valid, _ = undelay_sequence(
            audio_delays, dep_step_valid.unsqueeze(-1)
        )
        audio_mask = (
            audio_mask
            & undelayed_dep_valid.squeeze(-1)
            & (tgt_codes[:, 1 : 1 + self.cfg.dep_q, :] != self.cfg.zero_token_id)
        )

        text_logits, text_mask = undelay_sequence(
            self.cfg.delays[:1], delayed_text_logits
        )
        text_mask = text_mask & (tgt_codes[:, :1, :] != self.cfg.zero_token_id)

        return EDarchForwardOutput(
            text_logits=text_logits,
            text_mask=text_mask,
            audio_logits=audio_logits,
            audio_mask=audio_mask,
        )

    def compute_loss(
        self,
        codes: torch.Tensor,
        speaker_sim_bins: torch.Tensor,
        cfg_dropout_prob: float = 0.1,
        pad_text_weight: float = 0.10,
        eos_text_weight: float = 1.5,
        semantic_audio_weight: float = 10.0,
        src_mel: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 1 지도학습을 위해 동적 PAD 빈도 정규화가 적용된 한국어 텍스트·오디오 손실을 계산합니다."""
        (
            delayed_text_logits,
            delayed_audio_logits,
            dep_target_inputs,
            dep_step_valid,
        ) = self._forward_delayed(
            codes,
            src_mel=src_mel,
            speaker_sim_bins=speaker_sim_bins,
            cfg_dropout_prob=cfg_dropout_prob,
        )
        seq_len = codes.shape[2]
        s_idx = torch.arange(seq_len, device=codes.device).view(1, 1, seq_len)

        t_delay = self.cfg.delays[0]
        t_targets_grid = dep_target_inputs[:, :1, :]
        t_mask = (
            (s_idx >= t_delay)
            & (t_targets_grid >= 0)
            & (t_targets_grid < self.cfg.text_card)
        )
        t_targets = t_targets_grid[t_mask]
        t_logits = delayed_text_logits[t_mask]
        non_pad_acc = 0.0
        pred_word_rate = 0.0
        if t_targets.numel() > 0:
            t_ce = F.cross_entropy(t_logits.float(), t_targets, reduction="none")
            is_pad = t_targets == self.cfg.text_pad_id
            is_non_pad = ~is_pad
            pad_alpha = float(max(0.01, min(0.50, pad_text_weight)))

            if bool(is_non_pad.any().item()) and bool(is_pad.any().item()):
                non_pad_targets = t_targets[is_non_pad]
                non_pad_ce = t_ce[is_non_pad]
                word_w = torch.where(
                    non_pad_targets == self.cfg.text_eos_id,
                    torch.full_like(non_pad_ce, eos_text_weight),
                    torch.ones_like(non_pad_ce),
                )
                word_loss = (non_pad_ce * word_w).sum() / word_w.sum().clamp_min(1e-6)
                pad_loss = t_ce[is_pad].mean()
                text_loss = (1.0 - pad_alpha) * word_loss + pad_alpha * pad_loss
            elif bool(is_non_pad.any().item()):
                text_loss = t_ce[is_non_pad].mean()
            else:
                text_loss = t_ce.mean() * pad_alpha

            with torch.no_grad():
                if bool(is_non_pad.any().item()):
                    preds_at_words = t_logits[is_non_pad].argmax(dim=-1)
                    true_words = t_targets[is_non_pad]
                    non_pad_acc = float((preds_at_words == true_words).float().mean().item())
                    pred_word_rate = float(
                        (preds_at_words != self.cfg.text_pad_id).float().mean().item()
                    )
        else:
            text_loss = delayed_text_logits.float().sum() * 0.0

        q_dep = self.cfg.dep_q
        cb_weights = torch.ones(q_dep, device=codes.device, dtype=torch.float32)
        cb_weights[0] = semantic_audio_weight

        audio_delays = torch.tensor(
            self.cfg.delays[1 : 1 + q_dep],
            device=codes.device,
            dtype=torch.long,
        ).view(1, q_dep, 1)
        a_targets_grid = dep_target_inputs[:, 1 : 1 + q_dep, :]
        a_mask = (
            (s_idx >= audio_delays)
            & dep_step_valid
            & (a_targets_grid >= 0)
            & (a_targets_grid < self.cfg.audio_card)
        )
        a_weight_grid = cb_weights.view(1, q_dep, 1).expand_as(a_mask)
        a_targets = a_targets_grid[a_mask]
        a_logits = delayed_audio_logits[a_mask]
        a_weights = a_weight_grid[a_mask]
        if a_targets.numel() > 0:
            a_ce = F.cross_entropy(a_logits.float(), a_targets, reduction="none")
            audio_loss = (a_ce * a_weights).sum() / a_weights.sum().clamp_min(1e-6)
        else:
            audio_loss = delayed_audio_logits.float().sum() * 0.0

        total_loss = text_loss + audio_loss
        metrics = {
            "loss": float(total_loss.detach().cpu()),
            "text_loss": float(text_loss.detach().cpu()),
            "audio_loss": float(audio_loss.detach().cpu()),
            "word_acc": non_pad_acc,
            "speak_rate": pred_word_rate,
        }
        return total_loss, metrics

    def compute_token_log_probs(
        self,
        codes: torch.Tensor,
        speaker_sim_bins: Optional[torch.Tensor] = None,
        temp_text: float = 1.0,
        temp_audio: float = 1.0,
        top_k_text: int = 0,
        top_k_audio: int = 0,
        eos_suppress_steps: int = 0,
        cfg_coef: float = 1.0,
        src_mel: Optional[torch.Tensor] = None,
    ) -> EDarchSequenceLogProbs:
        """롤아웃 샘플링 조건(온도·Top-k·조기 EOS 억제·CFG)과 정합된 토큰 로그 확률을 추출합니다."""
        if temp_text <= 0.0 or temp_audio <= 0.0:
            raise ValueError(
                f"temp_text({temp_text}) 및 temp_audio({temp_audio})는 양수여야 합니다."
            )
        precomputed_src_emb: Optional[torch.Tensor] = None
        if src_mel is not None:
            precomputed_src_emb = self.encode_source_mel(src_mel, target_frames=int(codes.shape[2]))

        if cfg_coef != 1.0 and speaker_sim_bins is not None:
            (
                cond_t_logits,
                cond_a_logits,
                dep_target_inputs,
                dep_step_valid,
            ) = self._forward_delayed(
                codes,
                speaker_sim_bins=speaker_sim_bins,
                cfg_dropout_prob=0.0,
                precomputed_src_emb=precomputed_src_emb,
            )
            null_bins = torch.full_like(speaker_sim_bins, self.speaker_cond.null_idx)
            uncond_t_logits, uncond_a_logits, _, _ = self._forward_delayed(
                codes,
                speaker_sim_bins=null_bins,
                cfg_dropout_prob=0.0,
                precomputed_src_emb=precomputed_src_emb,
            )
            t_logits_fp32 = uncond_t_logits.float() + cfg_coef * (
                cond_t_logits.float() - uncond_t_logits.float()
            )
            a_logits_fp32 = uncond_a_logits.float() + cfg_coef * (
                cond_a_logits.float() - uncond_a_logits.float()
            )
        else:
            (
                delayed_text_logits,
                delayed_audio_logits,
                dep_target_inputs,
                dep_step_valid,
            ) = self._forward_delayed(
                codes,
                speaker_sim_bins=speaker_sim_bins,
                cfg_dropout_prob=0.0,
                precomputed_src_emb=precomputed_src_emb,
            )
            t_logits_fp32 = delayed_text_logits.float()
            a_logits_fp32 = delayed_audio_logits.float()

        seq_len = codes.shape[2]
        s_idx = torch.arange(seq_len, device=codes.device).view(1, 1, seq_len)

        t_delay = self.cfg.delays[0]
        t_targets_grid = dep_target_inputs[:, :1, :]
        t_mask = (
            (s_idx >= t_delay)
            & (t_targets_grid >= 0)
            & (t_targets_grid < self.cfg.text_card)
        )
        safe_t_targets = torch.where(
            t_mask, t_targets_grid, torch.zeros_like(t_targets_grid)
        )

        if eos_suppress_steps > 0:
            sup_len = min(seq_len, int(eos_suppress_steps))
            if sup_len > 0:
                eos_slice = t_logits_fp32[:, :, :sup_len, self.cfg.text_eos_id]
                not_eos_tgt = safe_t_targets[:, :, :sup_len] != self.cfg.text_eos_id
                t_logits_fp32 = t_logits_fp32.clone()
                t_logits_fp32[:, :, :sup_len, self.cfg.text_eos_id] = torch.where(
                    not_eos_tgt,
                    torch.full_like(eos_slice, float("-inf")),
                    eos_slice,
                )

        t_logits_scaled = (
            t_logits_fp32 / temp_text if temp_text != 1.0 else t_logits_fp32
        )
        t_logits_scaled = _mask_logits_top_k_with_targets(
            t_logits_scaled, top_k=top_k_text, safe_targets=safe_t_targets
        )
        t_logp_flat = -F.cross_entropy(
            t_logits_scaled.reshape(-1, self.cfg.text_card),
            safe_t_targets.reshape(-1),
            reduction="none",
        )
        text_log_probs = t_logp_flat.view_as(t_targets_grid).masked_fill(~t_mask, 0.0)

        q_dep = self.cfg.dep_q
        audio_delays = torch.tensor(
            self.cfg.delays[1 : 1 + q_dep],
            device=codes.device,
            dtype=torch.long,
        ).view(1, q_dep, 1)
        a_targets_grid = dep_target_inputs[:, 1 : 1 + q_dep, :]
        a_mask = (
            (s_idx >= audio_delays)
            & dep_step_valid
            & (a_targets_grid >= 0)
            & (a_targets_grid < self.cfg.audio_card)
        )
        safe_a_targets = torch.where(
            a_mask, a_targets_grid, torch.zeros_like(a_targets_grid)
        )
        a_logits_scaled = (
            a_logits_fp32 / temp_audio if temp_audio != 1.0 else a_logits_fp32
        )
        a_logits_scaled = _mask_logits_top_k_with_targets(
            a_logits_scaled, top_k=top_k_audio, safe_targets=safe_a_targets
        )
        a_logp_flat = -F.cross_entropy(
            a_logits_scaled.reshape(-1, self.cfg.audio_card),
            safe_a_targets.reshape(-1),
            reduction="none",
        )
        audio_log_probs = a_logp_flat.view_as(a_targets_grid).masked_fill(~a_mask, 0.0)

        return EDarchSequenceLogProbs(
            text_log_probs=text_log_probs,
            text_mask=t_mask,
            audio_log_probs=audio_log_probs,
            audio_mask=a_mask,
        )
