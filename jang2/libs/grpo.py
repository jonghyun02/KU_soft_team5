"""Stage 2 GRPO(Group Relative Policy Optimization) 정책 손실, KL 안전 제어 및 강화학습 루프 모듈."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import importlib
import math
from pathlib import Path
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

from libs.codec import MiniMimiCodec
from libs.config import EDarchConfig
from libs.env import atomic_torch_save, setup_device
from libs.grpo_rollout import (
    GRPOPromptDataset,
    GRPOPromptSample,
    RolloutBatch,
    evaluate_rollout_group_rewards,
    rollout_group_trajectories,
)
from libs.model import EDarchModel, EDarchSequenceLogProbs
from libs.optim import (
    AMPContext,
    apply_bf16_master_weights_if_supported,
    build_optimizer,
    build_warmup_cosine_scheduler,
    load_optimizer_state_safely,
    resolve_amp_context,
    resolve_optim_type,
    sanitize_optimizer_state_for_save,
    step_optimizer_with_clip,
)
from libs.training import (
    build_korean_decode_fn,
    discover_spm_tokenizer_path,
    run_live_translation_preview,
)


def _move_seq_lp(
    lp: EDarchSequenceLogProbs, target_device: torch.device
) -> EDarchSequenceLogProbs:
    """시퀀스 로그 확률 데이터클래스 내부 텐서들을 지정된 디바이스로 분리·이동합니다."""
    return EDarchSequenceLogProbs(
        text_log_probs=lp.text_log_probs.detach().to(target_device, non_blocking=True),
        text_mask=lp.text_mask.detach().to(target_device, non_blocking=True),
        audio_log_probs=lp.audio_log_probs.detach().to(target_device, non_blocking=True),
        audio_mask=lp.audio_mask.detach().to(target_device, non_blocking=True),
    )


def _average_metric_dicts(dicts: Sequence[dict[str, float]]) -> dict[str, float]:
    """여러 스텝에서 수집된 스칼라 메트릭 딕셔너리들의 키별 산술 평균을 반환합니다."""
    if not dicts:
        return {}
    keys = dicts[0].keys()
    denom = float(len(dicts))
    return {k: sum(float(d.get(k, 0.0)) for d in dicts) / denom for k in keys}


def compute_grpo_loss(
    policy_model: EDarchModel,
    rollout_codes: torch.Tensor,
    sim_bins: torch.Tensor,
    advantages: torch.Tensor,
    old_lp: EDarchSequenceLogProbs,
    ref_lp: Optional[EDarchSequenceLogProbs],
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    audio_pg_weight: float = 0.15,
    temp_text: float = 1.0,
    temp_audio: float = 1.0,
    top_k_text: int = 0,
    top_k_audio: int = 0,
    eos_suppress_steps: int = 0,
    cfg_coef: float = 1.0,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """텍스트 및 오디오 코드북에 대한 Clipped Surrogate 정책 손실과 Schulman k3 KL 페널티를 계산합니다."""
    new_lp = policy_model.compute_token_log_probs(
        rollout_codes,
        speaker_sim_bins=sim_bins,
        temp_text=temp_text,
        temp_audio=temp_audio,
        top_k_text=top_k_text,
        top_k_audio=top_k_audio,
        eos_suppress_steps=eos_suppress_steps,
        cfg_coef=cfg_coef,
    )
    dev = rollout_codes.device
    bsz = rollout_codes.shape[0]
    adv_t = advantages.to(device=dev, dtype=torch.float32).view(bsz, 1, 1)

    t_mask_f = new_lp.text_mask.float()
    t_denom = t_mask_f.sum(dim=(1, 2)).clamp_min(1.0)
    old_t_lp = old_lp.text_log_probs.to(dev, non_blocking=True).detach()
    t_log_ratio = (new_lp.text_log_probs - old_t_lp).clamp(-20.0, 20.0)
    t_ratio = torch.exp(t_log_ratio)
    t_surr1 = t_ratio * adv_t
    t_surr2 = torch.clamp(t_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    t_pg_per_tok = -torch.minimum(t_surr1, t_surr2) * t_mask_f
    text_pg_loss = (t_pg_per_tok.sum(dim=(1, 2)) / t_denom).mean()

    if ref_lp is not None and kl_coef > 0.0:
        t_ref_diff = (
            ref_lp.text_log_probs.to(dev, non_blocking=True) - new_lp.text_log_probs
        ).clamp(-20.0, 20.0)
        t_kl_per_tok = (torch.exp(t_ref_diff) - t_ref_diff - 1.0) * t_mask_f
        text_kl = (t_kl_per_tok.sum(dim=(1, 2)) / t_denom).mean()
    else:
        text_kl = text_pg_loss * 0.0

    dep_q = policy_model.train_dep_q
    cb_w = torch.ones(dep_q, device=dev, dtype=torch.float32)
    cb_w[0] = 5.0
    cb_w = cb_w / cb_w.mean()
    a_weight_mask = new_lp.audio_mask.float() * cb_w.view(1, dep_q, 1)
    a_denom = a_weight_mask.sum(dim=(1, 2)).clamp_min(1.0)

    if audio_pg_weight > 0.0:
        old_a_lp = old_lp.audio_log_probs.to(dev, non_blocking=True).detach()
        a_log_ratio = (new_lp.audio_log_probs - old_a_lp).clamp(-20.0, 20.0)
        a_ratio = torch.exp(a_log_ratio)
        a_surr1 = a_ratio * adv_t
        a_surr2 = torch.clamp(a_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        a_pg_per_tok = -torch.minimum(a_surr1, a_surr2) * a_weight_mask
        audio_pg_loss = (a_pg_per_tok.sum(dim=(1, 2)) / a_denom).mean()
    else:
        audio_pg_loss = text_pg_loss * 0.0

    if ref_lp is not None and kl_coef > 0.0:
        a_ref_diff = (
            ref_lp.audio_log_probs.to(dev, non_blocking=True) - new_lp.audio_log_probs
        ).clamp(-20.0, 20.0)
        a_kl_per_tok = (torch.exp(a_ref_diff) - a_ref_diff - 1.0) * a_weight_mask
        audio_kl = (a_kl_per_tok.sum(dim=(1, 2)) / a_denom).mean()
    else:
        audio_kl = text_pg_loss * 0.0

    audio_kl_scale = kl_coef * max(audio_pg_weight, 0.1) if kl_coef > 0.0 else 0.0
    total_loss = (
        text_pg_loss
        + kl_coef * text_kl
        + audio_pg_weight * audio_pg_loss
        + audio_kl_scale * audio_kl
    )

    metrics = {
        "loss": float(total_loss.detach().cpu().item()),
        "text_pg": float(text_pg_loss.detach().cpu().item()),
        "audio_pg": float(audio_pg_loss.detach().cpu().item()),
        "text_kl": float(text_kl.detach().cpu().item()),
        "audio_kl": float(audio_kl.detach().cpu().item()),
    }
    return total_loss, metrics


@torch.no_grad()
def _evaluate_grpo_validation(
    policy_model: EDarchModel,
    val_dataset: Any,
    max_prompts: int,
    args: argparse.Namespace,
    cfg: EDarchConfig,
    device: torch.device,
    amp: AMPContext,
    sp_decode_fn: Optional[Callable[[Sequence[int]], str]],
    custom_reward_fn: Optional[Callable[[GRPOPromptSample, RolloutBatch, int], float]] = None,
) -> dict[str, float]:
    """검증 프롬프트들에 대해 스트리밍 롤아웃 보상·BLEU·LAAL 평균을 평가합니다."""
    was_training = policy_model.training
    policy_model.eval()
    eval_n = min(len(val_dataset), max(1, max_prompts)) if max_prompts > 0 else len(val_dataset)
    collected: List[dict[str, float]] = []
    grp_sz = int(getattr(args, "group_size", getattr(args, "grpo_group_size", 4)))
    tail_sec = float(getattr(args, "max_tail_sec", getattr(args, "grpo_max_tail_sec", 5.0)))
    cfg_c = float(getattr(args, "rollout_cfg_coef", 1.0))
    t_txt = float(getattr(args, "temp_text", 0.7))
    t_aud = float(getattr(args, "temp_audio", 0.8))
    k_txt = int(getattr(args, "top_k_text", 50))
    k_aud = int(getattr(args, "top_k_audio", 250))
    w_bleu = float(getattr(args, "reward_bleu_weight", 1.0))
    w_lat = float(getattr(args, "reward_latency_weight", 0.15))
    w_aud = float(getattr(args, "reward_audio_weight", 0.10))
    min_wait = int(getattr(args, "min_wait_frames", 3))
    try:
        for idx in range(eval_n):
            prompt = val_dataset[idx]
            rollout = rollout_group_trajectories(
                model=policy_model,
                prompt=prompt,
                group_size=max(1, min(2, grp_sz)),
                max_tail_sec=tail_sec,
                rollout_cfg_coef=cfg_c,
                temp_text=max(0.2, t_txt * 0.5),
                temp_audio=t_aud,
                top_k_text=k_txt,
                top_k_audio=k_aud,
                device=device,
                use_amp=amp.enabled,
                amp_dtype=amp.dtype,
            )
            _, _, r_stats = evaluate_rollout_group_rewards(
                prompt=prompt,
                rollout=rollout,
                cfg=cfg,
                bleu_weight=w_bleu,
                latency_weight=w_lat,
                audio_weight=w_aud,
                min_wait_frames=min_wait,
                sp_decode_fn=sp_decode_fn,
                custom_reward_fn=custom_reward_fn,
            )
            collected.append(r_stats)
    finally:
        if was_training:
            policy_model.train()

    avg = _average_metric_dicts(collected)
    return {
        "val_reward_mean": avg.get("reward_mean", 0.0),
        "val_bleu_mean": avg.get("bleu_mean", 0.0),
        "val_laal_sec_mean": avg.get("laal_sec_mean", 0.0),
    }


def run_grpo_training(args: argparse.Namespace) -> None:
    """Stage 2 GRPO 동시통역 강화학습 전체 롤아웃·보상·정책 최적화 루프를 실행합니다."""
    if args.group_size < 2:
        raise ValueError(
            f"--group-size({args.group_size})는 그룹 상대 우위 계산을 위해 2 이상이어야 합니다."
        )
    if args.ppo_epochs < 1:
        raise ValueError(f"--ppo-epochs({args.ppo_epochs})는 1 이상이어야 합니다.")
    if args.grad_accum_steps < 1:
        raise ValueError(f"--grad-accum-steps({args.grad_accum_steps})는 1 이상이어야 합니다.")

    device = setup_device(cpu_only=args.cpu, seed=args.seed, tag="GRPO")
    cpu_dev = torch.device("cpu")

    start_epoch = 1
    global_step = 0
    best_val_reward = float("-inf")
    resume_ckpt = None
    codec_type = "external_mimi" if args.data_dir is not None else "mini_demo"
    saved_codec_state = None
    default_sim_bin: Optional[int] = None

    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"--resume 체크포인트를 찾을 수 없습니다: {args.resume}")
        print(f"[GRPO] Stage 2 체크포인트에서 재개: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(resume_ckpt["config"])
        cfg.train_on_source_audio = False
        codec_type = resume_ckpt.get("codec_type", codec_type)
        saved_codec_state = resume_ckpt.get("codec_state_dict")
        if resume_ckpt.get("default_sim_bin") is not None:
            default_sim_bin = int(resume_ckpt["default_sim_bin"])
        best_val_reward = float(resume_ckpt.get("best_val_reward", float("-inf")))
        policy_model = EDarchModel(cfg)
        policy_model.load_state_dict_for_inference(resume_ckpt["model_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        global_step = int(resume_ckpt.get("global_step", 0))
    elif args.init_from is not None and args.init_from.exists():
        print(f"[GRPO] Stage 1 초기 정책 로드: {args.init_from}")
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(init_ckpt["config"])
        cfg.train_on_source_audio = False
        codec_type = init_ckpt.get("codec_type", codec_type)
        saved_codec_state = init_ckpt.get("codec_state_dict")
        if init_ckpt.get("default_sim_bin") is not None:
            default_sim_bin = int(init_ckpt["default_sim_bin"])
        policy_model = EDarchModel(cfg)
        policy_model.load_state_dict_for_inference(init_ckpt["model_state_dict"])
        del init_ckpt
    else:
        print(
            f"[GRPO] Stage 1 체크포인트({args.init_from}) 없음 -> '{args.preset}' 프리셋으로 새 정책 초기화"
        )
        cfg = EDarchConfig.from_preset(args.preset)
        cfg.train_on_source_audio = False
        if args.ko_vocab_size is not None:
            cfg.text_card = args.ko_vocab_size
        policy_model = EDarchModel(cfg)

    if default_sim_bin is None:
        default_sim_bin = cfg.num_speaker_sim_bins - 1

    ref_model: Optional[EDarchModel] = None
    ref_device = torch.device(
        "cuda" if (args.ref_device == "cuda" and device.type == "cuda") else "cpu"
    )
    if args.kl_coef > 0.0:
        ref_source_path = (
            args.init_from
            if (args.resume is not None and args.init_from is not None and args.init_from.exists())
            else None
        )
        if ref_source_path is not None:
            ref_ckpt = torch.load(ref_source_path, map_location="cpu", weights_only=True)
            ref_model = EDarchModel(copy.deepcopy(cfg))
            ref_model.load_state_dict_for_inference(ref_ckpt["model_state_dict"])
            del ref_ckpt
        else:
            ref_model = copy.deepcopy(policy_model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        if ref_device.type == "cuda":
            ref_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            ref_model = ref_model.to(device=ref_device, dtype=ref_dtype)
        else:
            ref_model = ref_model.to(device=ref_device)
        print(f"[GRPO] 동결 기준 모델(Reference Policy) 준비 완료 (device={ref_device}, kl_coef={args.kl_coef})")

    use_bf16_weights = bool(getattr(args, "bf16_weights", False))
    policy_model = apply_bf16_master_weights_if_supported(
        policy_model, device=device, enabled=use_bf16_weights, tag="GRPO"
    )
    if args.grad_checkpointing:
        policy_model.set_gradient_checkpointing(True)
        print("[GRPO] Gradient Checkpointing 활성화됨")

    demo_codec: Optional[MiniMimiCodec] = None
    if args.data_dir is None:
        demo_codec = MiniMimiCodec(cfg).to(device).eval()
        if saved_codec_state is not None:
            demo_codec.load_state_dict(saved_codec_state)
    saved_codec_state = None

    sp_model_path = discover_spm_tokenizer_path(
        getattr(args, "sp_model", None),
        [args.data_dir, getattr(args, "val_data_dir", None)],
    )
    sp_decode_fn = build_korean_decode_fn(sp_model_path, cfg)
    if sp_model_path is not None and sp_decode_fn is not None:
        print(f"[GRPO] 한국어 SentencePiece 토크나이저 연결 완료: {sp_model_path}")

    custom_reward_fn: Optional[Callable[[GRPOPromptSample, RolloutBatch, int], float]] = None
    if args.hooks_module is not None:
        mod = importlib.import_module(args.hooks_module)
        custom_reward_fn = getattr(mod, "custom_reward_fn", None)

    prompt_dataset: Optional[GRPOPromptDataset] = None
    val_prompt_dataset: Optional[GRPOPromptDataset] = None
    preview_pt_files: List[Path] = []
    if args.data_dir is not None:
        prompt_dataset = GRPOPromptDataset(
            data_dir=args.data_dir,
            crop_src_frames=args.crop_src_frames,
            cfg=cfg,
            default_sim_bin=default_sim_bin,
        )
        prompts_per_epoch = len(prompt_dataset)
        preview_pt_files = list(prompt_dataset.files[:2])
        print(
            f"[GRPO] 프롬프트 데이터셋 로드 완료: {prompts_per_epoch}개 샘플 "
            f"(group_size={args.group_size}, crop_src_frames={args.crop_src_frames})"
        )

        val_dir = getattr(args, "val_data_dir", None)
        if val_dir is not None and val_dir.exists() and any(val_dir.rglob("*.pt")):
            val_prompt_dataset = GRPOPromptDataset(
                data_dir=val_dir,
                crop_src_frames=args.crop_src_frames,
                cfg=cfg,
                default_sim_bin=default_sim_bin,
            )
            preview_pt_files = list(val_prompt_dataset.files[:2])
            print(f"[GRPO] 검증(val) 프롬프트 데이터셋 로드 완료: {len(val_prompt_dataset)}개 샘플 ({val_dir})")
    else:
        prompts_per_epoch = args.steps_per_epoch
        print(
            f"[GRPO] --data-dir 미지정 -> 합성 프롬프트 데모 모드 "
            f"(epochs={args.epochs}, steps/epoch={prompts_per_epoch}, G={args.group_size})"
        )

    outer_updates_per_epoch = max(1, math.ceil(prompts_per_epoch / args.grad_accum_steps))
    total_updates = outer_updates_per_epoch * max(1, args.epochs)
    warmup_steps = (
        args.warmup_steps if args.warmup_steps is not None else max(1, int(total_updates * 0.05))
    )

    optim_type = resolve_optim_type(
        optim_arg=getattr(args, "optim", "adamw"),
        use_8bit_adam=bool(getattr(args, "use_8bit_adam", False)),
        device=device,
        tag="GRPO",
    )
    optimizer = build_optimizer(
        model=policy_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optim_type=optim_type,
        tag="GRPO",
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_updates=total_updates,
        warmup_steps=warmup_steps,
        min_total_ratio=float(getattr(args, "lr_min_ratio", 0.02)),
        mode="max",
        patience=int(getattr(args, "lr_patience", 1000)),
        epoch_patience=int(getattr(args, "lr_epoch_patience", 1)),
        factor=float(getattr(args, "lr_factor", 0.5)),
        threshold=float(getattr(args, "lr_threshold", 1e-3)),
        cooldown=int(getattr(args, "lr_cooldown", 200)),
    )
    amp = resolve_amp_context(device=device, no_amp=args.no_amp)

    if resume_ckpt is not None:
        if "optimizer_state_dict" in resume_ckpt:
            load_optimizer_state_safely(
                optimizer=optimizer,
                state_dict=resume_ckpt["optimizer_state_dict"],
                saved_optim_type=resume_ckpt.get("optim_type"),
                current_optim_type=optim_type,
                tag="GRPO",
            )
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if resume_ckpt.get("scaler_state_dict") is not None and amp.scaler.is_enabled():
            amp.scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        resume_ckpt = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if start_epoch > args.epochs:
        print(f"[GRPO] 이미 epoch {start_epoch - 1}까지 완료되어 있습니다 (--epochs={args.epochs}).")
        return

    def _build_synthetic_prompts() -> List[GRPOPromptSample]:
        assert demo_codec is not None
        out: List[GRPOPromptSample] = []
        s_len = max(4, args.demo_src_frames)
        n_samples = s_len * demo_codec.hop_length
        for i in range(prompts_per_epoch):
            with torch.no_grad():
                wav = torch.randn(1, 1, n_samples, device=device) * 0.1
                codes = demo_codec.encode(wav).squeeze(0).cpu()
                sil_wav = torch.zeros(1, 1, 4 * demo_codec.hop_length, device=device)
                sil_c = demo_codec.encode(sil_wav).squeeze(0)[:, -1:].cpu()
            ref_toks = torch.randint(4, min(64, cfg.text_card), (max(3, s_len // 3),)).tolist()
            out.append(
                GRPOPromptSample(
                    name=f"demo_{i:03d}",
                    src_codes=codes,
                    silence_code=sil_c,
                    ref_tokens=[int(t) for t in ref_toks],
                    src_start_frames=[0],
                    src_end_frames=[s_len],
                    ref_token_groups=[[int(t) for t in ref_toks]],
                    sim_bin=default_sim_bin,
                )
            )
        return out

    best_save_path = args.save_path.with_name(f"{args.save_path.stem}_best{args.save_path.suffix}")
    last_metrics: dict[str, float] = {}

    def _build_grpo_payload(ep_val: int, metrics_val: dict[str, float]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "config": asdict(cfg),
            "stage": "grpo_stage2",
            "codec_type": codec_type,
            "optim_type": optim_type,
            "default_sim_bin": default_sim_bin,
            "rollout_cfg_coef": float(args.rollout_cfg_coef),
            "best_val_reward": best_val_reward,
            "model_state_dict": policy_model.state_dict(),
            "optimizer_state_dict": sanitize_optimizer_state_for_save(optimizer.state_dict()),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": amp.scaler.state_dict() if amp.scaler.is_enabled() else None,
            "epoch": ep_val,
            "global_step": global_step,
            "last_metrics": dict(metrics_val),
        }
        if demo_codec is not None:
            payload["codec_state_dict"] = demo_codec.state_dict()
        return payload

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        if prompt_dataset is not None:
            perm = torch.randperm(len(prompt_dataset)).tolist()
            prompt_indices = perm
            synth_prompts: Optional[List[GRPOPromptSample]] = None
        else:
            synth_prompts = _build_synthetic_prompts()
            prompt_indices = list(range(len(synth_prompts)))

        num_prompts = len(prompt_indices)
        epoch_stats: List[dict[str, float]] = []

        for win_start in range(0, num_prompts, args.grad_accum_steps):
            win_indices = prompt_indices[win_start : win_start + args.grad_accum_steps]
            accum_denom = len(win_indices)

            window_records: List[
                Tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    EDarchSequenceLogProbs,
                    Optional[EDarchSequenceLogProbs],
                    int,
                ]
            ] = []
            win_reward_stats: List[dict[str, float]] = []

            for step_offset, p_idx in enumerate(win_indices, start=1):
                global_prompt_idx = win_start + step_offset
                if prompt_dataset is not None:
                    prompt = prompt_dataset[p_idx]
                else:
                    assert synth_prompts is not None
                    prompt = synth_prompts[p_idx]

                rollout = rollout_group_trajectories(
                    model=policy_model,
                    prompt=prompt,
                    group_size=args.group_size,
                    max_tail_sec=args.max_tail_sec,
                    rollout_cfg_coef=args.rollout_cfg_coef,
                    temp_text=args.temp_text,
                    temp_audio=args.temp_audio,
                    top_k_text=args.top_k_text,
                    top_k_audio=args.top_k_audio,
                    device=device,
                    use_amp=amp.enabled,
                    amp_dtype=amp.dtype,
                )

                _, advantages, r_stats = evaluate_rollout_group_rewards(
                    prompt=prompt,
                    rollout=rollout,
                    cfg=cfg,
                    bleu_weight=args.reward_bleu_weight,
                    latency_weight=args.reward_latency_weight,
                    audio_weight=args.reward_audio_weight,
                    min_wait_frames=args.min_wait_frames,
                    sp_decode_fn=sp_decode_fn,
                    custom_reward_fn=custom_reward_fn,
                )
                win_reward_stats.append(r_stats)

                if float(advantages.abs().max().item()) < 1e-6:
                    epoch_stats.append(
                        {
                            **r_stats,
                            "loss": 0.0,
                            "text_pg": 0.0,
                            "audio_pg": 0.0,
                            "text_kl": 0.0,
                            "audio_kl": 0.0,
                        }
                    )
                    continue

                roll_codes_gpu = rollout.rollout_codes
                sim_bins_gpu = torch.full(
                    (args.group_size,), prompt.sim_bin, dtype=torch.long, device=device
                )

                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp.dtype, enabled=amp.enabled
                    ):
                        old_lp_gpu = policy_model.compute_token_log_probs(
                            roll_codes_gpu,
                            speaker_sim_bins=sim_bins_gpu,
                            temp_text=args.temp_text,
                            temp_audio=args.temp_audio,
                            top_k_text=args.top_k_text,
                            top_k_audio=args.top_k_audio,
                            eos_suppress_steps=rollout.eos_suppress_steps,
                            cfg_coef=args.rollout_cfg_coef,
                        )
                    old_lp_cpu = _move_seq_lp(old_lp_gpu, cpu_dev)
                    del old_lp_gpu

                    ref_lp_cpu: Optional[EDarchSequenceLogProbs] = None
                    if ref_model is not None and args.kl_coef > 0.0:
                        ref_codes = roll_codes_gpu.to(ref_device, non_blocking=True)
                        ref_bins = sim_bins_gpu.to(ref_device, non_blocking=True)
                        with torch.amp.autocast(
                            device_type=ref_device.type,
                            dtype=amp.dtype,
                            enabled=(amp.enabled and ref_device.type == "cuda"),
                        ):
                            ref_lp_dev = ref_model.compute_token_log_probs(
                                ref_codes,
                                speaker_sim_bins=ref_bins,
                                temp_text=args.temp_text,
                                temp_audio=args.temp_audio,
                                top_k_text=args.top_k_text,
                                top_k_audio=args.top_k_audio,
                                eos_suppress_steps=rollout.eos_suppress_steps,
                                cfg_coef=args.rollout_cfg_coef,
                            )
                        ref_lp_cpu = _move_seq_lp(ref_lp_dev, cpu_dev)
                        del ref_lp_dev, ref_codes, ref_bins

                window_records.append(
                    (
                        roll_codes_gpu.detach().cpu(),
                        sim_bins_gpu.detach().cpu(),
                        advantages.detach().cpu(),
                        old_lp_cpu,
                        ref_lp_cpu,
                        rollout.eos_suppress_steps,
                    )
                )

            if not window_records:
                continue

            policy_model.train()
            win_pg_stats: List[dict[str, float]] = []

            for ppo_ep in range(args.ppo_epochs):
                is_last_ppo = ppo_ep == args.ppo_epochs - 1
                sched_for_step = scheduler if is_last_ppo else None
                optimizer.zero_grad(set_to_none=True)

                for (
                    codes_cpu,
                    bins_cpu,
                    adv_cpu,
                    old_lp_c,
                    ref_lp_c,
                    sup_steps,
                ) in window_records:
                    codes_g = codes_cpu.to(device, non_blocking=True)
                    bins_g = bins_cpu.to(device, non_blocking=True)
                    adv_g = adv_cpu.to(device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp.dtype, enabled=amp.enabled
                    ):
                        loss, pg_m = compute_grpo_loss(
                            policy_model=policy_model,
                            rollout_codes=codes_g,
                            sim_bins=bins_g,
                            advantages=adv_g,
                            old_lp=old_lp_c,
                            ref_lp=ref_lp_c,
                            clip_eps=args.clip_eps,
                            kl_coef=args.kl_coef,
                            audio_pg_weight=args.audio_pg_weight,
                            temp_text=args.temp_text,
                            temp_audio=args.temp_audio,
                            top_k_text=args.top_k_text,
                            top_k_audio=args.top_k_audio,
                            eos_suppress_steps=sup_steps,
                            cfg_coef=args.rollout_cfg_coef,
                        )
                        scaled_loss = loss / float(accum_denom)

                    if amp.scaler.is_enabled():
                        amp.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    win_pg_stats.append(pg_m)

                win_reward_avg = (
                    sum(float(r.get("reward_mean", 0.0)) for r in win_reward_stats)
                    / max(1, len(win_reward_stats))
                )
                stepped = step_optimizer_with_clip(
                    model=policy_model,
                    optimizer=optimizer,
                    scheduler=sched_for_step,
                    scaler=amp.scaler,
                    grad_clip=args.grad_clip,
                    step_metric=win_reward_avg if is_last_ppo else None,
                )
                if stepped and is_last_ppo:
                    global_step += 1
                    save_every = int(getattr(args, "save_every", 0))
                    is_last_window = (win_start + len(win_indices)) >= num_prompts
                    if save_every > 0 and global_step % save_every == 0 and not is_last_window:
                        mid_stats = {
                            **_average_metric_dicts(win_reward_stats),
                            **_average_metric_dicts(win_pg_stats),
                        }
                        atomic_torch_save(_build_grpo_payload(max(0, epoch - 1), mid_stats), args.save_path)
                        print(
                            f"  [Checkpoint] GRPO 중간 체크포인트 저장 완료 (opt_step={global_step}): {args.save_path}"
                        )

            merged_win = {
                **_average_metric_dicts(win_reward_stats),
                **_average_metric_dicts(win_pg_stats),
            }
            epoch_stats.append(merged_win)
            last_metrics = merged_win

            global_prompt_end = win_start + len(win_indices)
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  [GRPO Epoch {epoch}/{args.epochs} | Prompt {global_prompt_end}/{num_prompts} (opt={global_step})] "
                f"R={merged_win.get('reward_mean', 0.0):+.3f} "
                f"BLEU={merged_win.get('bleu_mean', 0.0) * 100.0:.2f} "
                f"LAAL={merged_win.get('laal_sec_mean', 0.0):.2f}s "
                f"EOS={merged_win.get('eos_rate', 0.0) * 100.0:.0f}% "
                f"KL(t/a)={merged_win.get('text_kl', 0.0):.4f}/{merged_win.get('audio_kl', 0.0):.4f} "
                f"lr={cur_lr:.2e}"
            )

        ep_avg = _average_metric_dicts(epoch_stats)
        last_metrics = ep_avg
        val_msg = ""
        improved_val = False
        epoch_monitor_reward = ep_avg.get("reward_mean", 0.0)
        if val_prompt_dataset is not None:
            val_metrics = _evaluate_grpo_validation(
                policy_model=policy_model,
                val_dataset=val_prompt_dataset,
                max_prompts=getattr(args, "max_val_prompts", 32),
                args=args,
                cfg=cfg,
                device=device,
                amp=amp,
                sp_decode_fn=sp_decode_fn,
                custom_reward_fn=custom_reward_fn,
            )
            last_metrics.update(val_metrics)
            val_r = val_metrics["val_reward_mean"]
            epoch_monitor_reward = val_r
            val_msg = (
                f" | val_R={val_r:+.3f} "
                f"val_BLEU={val_metrics['val_bleu_mean'] * 100.0:.2f} "
                f"val_LAAL={val_metrics['val_laal_sec_mean']:.2f}s"
            )
            if val_r > best_val_reward:
                best_val_reward = val_r
                improved_val = True
        elif epoch_monitor_reward > best_val_reward:
            best_val_reward = epoch_monitor_reward
            improved_val = True

        scheduler.observe_epoch_metric(epoch_monitor_reward)
        elapsed_m = (time.perf_counter() - ep_t0) / 60.0
        print(
            f"[GRPO Epoch {epoch}/{args.epochs} 완료 ({elapsed_m:.1f}분)] "
            f"avg_R={ep_avg.get('reward_mean', 0.0):+.3f} "
            f"avg_BLEU={ep_avg.get('bleu_mean', 0.0) * 100.0:.2f} "
            f"avg_LAAL={ep_avg.get('laal_sec_mean', 0.0):.2f}s{val_msg}"
        )

        if preview_pt_files:
            run_live_translation_preview(
                model=policy_model,
                sample_paths=preview_pt_files,
                cfg=cfg,
                device=device,
                amp=amp,
                decode_fn=sp_decode_fn,
                max_samples=2,
                tag=f"GRPO Epoch {epoch}",
            )

        checkpoint = _build_grpo_payload(epoch, last_metrics)
        atomic_torch_save(checkpoint, args.save_path)
        print(f"  -> Stage 2 GRPO 체크포인트 저장됨: {args.save_path}")
        if improved_val:
            atomic_torch_save(checkpoint, best_save_path)
            print(f"  -> 최고 검증 보상(reward={best_val_reward:+.4f}) 갱신 저장됨: {best_save_path}")

    print(f"\n[Done] Stage 2 GRPO 강화학습 완료 (최종 체크포인트: {args.save_path})")
