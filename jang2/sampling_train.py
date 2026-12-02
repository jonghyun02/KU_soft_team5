"""코랩 T4(15GB)~96GB VRAM 범용 5000개 비복원 샘플링, 코사인 동적 LR, 5개 캐시 제한 및 중단 즉시 재개 학습 스크립트."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from libs.config import (
    DEFAULT_MIMI_MODEL,
    DEFAULT_PRETRAINED_LLM,
    DEFAULT_SRC_AUDIO_ENCODER,
    EDarchConfig,
)
from libs.env import add_env_cli_args, atomic_torch_save, ensure_venv_and_reexec, setup_device
from libs.grpo import (
    _average_metric_dicts,
    _evaluate_grpo_validation,
    _move_seq_lp,
    compute_grpo_loss,
)
from libs.grpo_rollout import (
    GRPOPromptDataset,
    GRPOPromptSample,
    evaluate_rollout_group_rewards,
    rollout_group_trajectories,
)
from libs.model import EDarchModel
from libs.optim import (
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
    MAX_CACHE_LIMIT,
    CollatePad,
    PreprocessedPtDataset,
    _GLOBAL_PT_CACHE,
    _evaluate_sft_validation,
    _unpack_sft_batch,
    build_korean_decode_fn,
    discover_spm_tokenizer_path,
    enforce_checkpoint_cache_limit,
    forward_backward_with_oom_split,
    load_and_validate_pt_item,
    read_existing_checkpoint_loss,
    resolve_t4_compatible_batch_plan,
    run_live_translation_preview,
    select_non_overlapping_epoch_files,
)


def _fast_collect_pt_files(root_dir: Path) -> List[Path]:
    """대용량 디렉터리 트리에서 `os.scandir` 스택 탐색으로 모든 `.pt` 파일 경로를 고속 수집합니다."""
    if not root_dir.exists():
        raise FileNotFoundError(f"데이터셋 경로를 찾을 수 없습니다: {root_dir}")
    found: List[str] = []
    stack: List[str] = [str(root_dir)]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".pt"):
                        found.append(entry.path)
        except OSError:
            continue
    found.sort()
    if not found:
        raise FileNotFoundError(f"{root_dir} 내부에서 학습용 .pt 파일을 찾지 못했습니다.")
    return [Path(p) for p in found]


def _resolve_train_and_val_files(
    src_loc: Path, val_loc: Optional[Path], max_val_samples: int, seed: int
) -> Tuple[List[Path], List[Path]]:
    """소스 경로의 `train`/`val` 하위 구조를 자동 인식하여 학습 및 검증 `.pt` 목록을 분리합니다."""
    train_sub = src_loc / "train"
    val_sub = val_loc if val_loc is not None else (src_loc / "val")
    if train_sub.exists() and train_sub.is_dir():
        train_files = _fast_collect_pt_files(train_sub)
        val_all = _fast_collect_pt_files(val_sub) if (val_sub.exists() and val_sub.is_dir()) else []
    else:
        all_files = _fast_collect_pt_files(src_loc)
        if val_loc is not None and val_loc.exists():
            train_files, val_all = all_files, _fast_collect_pt_files(val_loc)
        else:
            rng = random.Random(seed)
            shuffled = list(all_files)
            rng.shuffle(shuffled)
            v_cnt = min(max_val_samples, max(1, len(shuffled) // 50))
            val_all = sorted(shuffled[:v_cnt])
            val_set = set(val_all)
            train_files = [p for p in all_files if p not in val_set]

    if len(val_all) > max_val_samples > 0:
        val_all = sorted(random.Random(seed + 7).sample(val_all, max_val_samples))
    return train_files, val_all


def _bucket_sort_epoch_files(files: Sequence[Path], batch_size: int, seed: int) -> List[Path]:
    """패딩 낭비를 줄이기 위해 선택된 파일들을 파일 크기 버킷 단위로 묶은 뒤 배치 순서를 셔플합니다."""
    sized: List[Tuple[int, Path]] = []
    for p in files:
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 0
        sized.append((sz, p))
    sized.sort(key=lambda pair: pair[0])

    mega_chunk = max(batch_size * 16, 128)
    batched_list: List[List[Path]] = []
    for i in range(0, len(sized), mega_chunk):
        sub = [pair[1] for pair in sized[i : i + mega_chunk]]
        for b_start in range(0, len(sub), max(1, batch_size)):
            batched_list.append(sub[b_start : b_start + max(1, batch_size)])

    random.Random(seed).shuffle(batched_list)
    return [p for batch in batched_list for p in batch]


def _resolve_output_paths(
    cp_loc: Path, save_loc: Path
) -> Tuple[Path, Path, Path, Path, Path, Path]:
    """체크포인트 폴더와 최종 가중치 경로를 정규화하여 Stage 1·2 저장 경로들을 반환합니다."""
    cp_dir = cp_loc.with_suffix("") if cp_loc.suffix.lower() == ".pt" else cp_loc
    cp_dir.mkdir(parents=True, exist_ok=True)
    if save_loc.suffix.lower() == ".pt":
        final_save = save_loc
        final_save.parent.mkdir(parents=True, exist_ok=True)
    else:
        save_loc.mkdir(parents=True, exist_ok=True)
        final_save = save_loc / "EDarch_ckpt.pt"

    final_best = final_save.with_name(f"{final_save.stem}_best{final_save.suffix}")
    sft_save = final_save.with_name(f"{final_save.stem}_sft{final_save.suffix}")
    sft_best = final_save.with_name(f"{final_save.stem}_sft_best{final_save.suffix}")
    sft_latest_cp = cp_dir / "EDarch_sft_latest_ckpt.pt"
    return cp_dir, final_save, final_best, sft_save, sft_best, sft_latest_cp


def build_sampling_train_parser() -> argparse.ArgumentParser:
    """`--src_loc`, `--cp_loc`, `--save_loc`를 입력받는 T4~96GB 범용 5000개 비복원 샘플링 학습 파서를 생성합니다."""
    parser = argparse.ArgumentParser(
        description="T4~96GB VRAM 자동 적응형 5000개 비복원 샘플링 학습 스크립트 (코사인 동적 LR & 최대 5개 캐시)"
    )
    add_env_cli_args(parser, include_seed=False)
    parser.add_argument("--src_loc", "--src-loc", "--data-dir", dest="src_loc", type=Path, required=True, help="전처리된 .pt 데이터셋 폴더 경로")
    parser.add_argument("--cp_loc", "--cp-loc", dest="cp_loc", type=Path, required=True, help="에폭마다 가중치 체크포인트를 저장할 폴더 경로 (최대 5개 캐시 유지)")
    parser.add_argument("--save_loc", "--save-loc", "--save-path", dest="save_loc", type=Path, required=True, help="최소 손실(Best) 가중치(.pt) 저장 파일 또는 폴더 경로")
    parser.add_argument("--val_loc", "--val-loc", "--val-data-dir", dest="val_loc", type=Path, default=None, help="검증 데이터셋 경로")
    parser.add_argument(
        "--tokenizer",
        "--sp-model",
        dest="sp_model",
        type=Path,
        default=None,
        help="실시간 번역 프리뷰 및 GRPO BLEU 평가용 토크나이저 경로 (미지정 시 edarch_tokenizer.json 또는 LLM 토크나이저 자동 사용)",
    )

    parser.add_argument(
        "--llm_backbone",
        "--llm-backbone",
        dest="llm_backbone",
        type=str,
        default=DEFAULT_PRETRAINED_LLM,
        help=f"사전학습 영·한 HuggingFace LLM 백본 ID 또는 로컬 경로 (기본값: {DEFAULT_PRETRAINED_LLM})",
    )
    parser.add_argument(
        "--src_audio_encoder",
        "--src-audio-encoder",
        dest="src_audio_encoder",
        type=str,
        default=DEFAULT_SRC_AUDIO_ENCODER,
        help=f"영어 인식용 사전학습 Block-Causal Whisper 인코더 ID 또는 경로 (기본값: {DEFAULT_SRC_AUDIO_ENCODER})",
    )
    parser.add_argument(
        "--init_mimi_codebooks",
        "--init-mimi-codebooks",
        dest="init_mimi_codebooks",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"타깃 한국어 audio_embs 초기화용 사전학습 Mimi 모델 ID (필수, 기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument(
        "--num_codebooks",
        "--num-codebooks",
        dest="num_codebooks",
        type=int,
        choices=(8, 16),
        default=8,
        help="타깃 한국어 Mimi 코드북 수 Q (기본값: 8)",
    )
    parser.add_argument(
        "--init_from",
        "--init-from",
        dest="init_from",
        type=Path,
        default=None,
        help="기존 EDarch 체크포인트에서 가중치 초기화",
    )
    parser.add_argument(
        "--freeze_llm_epochs",
        "--freeze-llm-epochs",
        dest="freeze_llm_epochs",
        type=int,
        default=1,
        help="Stage 1a 어댑터/Depformer 워밍업 동안 LLM·Whisper를 동결할 에폭 수 (기본값: 1)",
    )
    parser.add_argument(
        "--llm_lr_scale",
        "--llm-lr-scale",
        dest="llm_lr_scale",
        type=float,
        default=0.15,
        help="사전학습 LLM 백본 차등 학습률 배율 (기본값: 0.15)",
    )
    parser.add_argument(
        "--src_audio_chunk_frames",
        "--src-audio-chunk-frames",
        dest="src_audio_chunk_frames",
        type=int,
        default=4,
        help="Block-Causal Whisper 청크 크기(12.5Hz 프레임 수, 기본값: 4 = 320ms)",
    )
    parser.add_argument(
        "--unfreeze_audio_encoder_layers",
        "--unfreeze-audio-encoder-layers",
        dest="unfreeze_audio_encoder_layers",
        type=int,
        default=2,
        help="Stage 1b 전체 SFT 시 미세조정할 Whisper 상위 층 개수 (0이면 완전 동결, 기본값: 2)",
    )
    parser.add_argument(
        "--audio_encoder_lr_scale",
        "--audio-encoder-lr-scale",
        dest="audio_encoder_lr_scale",
        type=float,
        default=0.05,
        help="Whisper 미세조정 층 차등 학습률 배율 (기본값: 0.05)",
    )
    parser.add_argument(
        "--sample_size",
        "--sample-size",
        dest="sample_size",
        type=int,
        default=5000,
        help="에폭당 비복원 추출로 학습에 사용할 파일 개수 (기본값: 5000)",
    )
    parser.add_argument("--max_val_samples", type=int, default=500, help="검증에 사용할 최대 샘플 수 (기본값: 500)")
    parser.add_argument("--crop_frames", type=int, default=600, help="최대 학습 프레임 수 (T4에서는 자동으로 450으로 안전 조정)")
    parser.add_argument("--epochs", type=int, default=10, help="Stage 1 SFT 총 학습 에폭 수 (기본값: 10)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=32, help="목표 마이크로 배치 크기 (T4에서는 자동으로 2로 조정 후 누적 스텝 확대)")
    parser.add_argument("--grad_accum_steps", "--grad-accum-steps", dest="grad_accum_steps", type=int, default=2, help="그래디언트 누적 스텝 (T4에서는 유효 배치 유지를 위해 자동 확대)")
    parser.add_argument("--num_workers", "--num-workers", dest="num_workers", type=int, default=2, help="DataLoader 워커 수")
    parser.add_argument("--lr", type=float, default=2e-4, help="코사인 스케줄러 최대 학습률 (기본값: 2e-4)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--cfg_dropout", type=float, default=0.1, help="CFG 조건 드롭아웃 확률")
    parser.add_argument("--pad_text_weight", "--pad-text-weight", dest="pad_text_weight", type=float, default=0.10, help="PAD(3) 침묵 토큰 동적 가중치 비율 (기본값: 0.10)")
    parser.add_argument("--preview_samples", "--preview-samples", dest="preview_samples", type=int, default=2, help="에폭마다 실제 한국어 스트리밍 번역 결과를 출력할 샘플 수")
    parser.add_argument("--save_every", type=int, default=100, help="에폭 도중 중단 복원용 체크포인트 자동 저장 옵티마이저 스텝 주기 (기본값: 100)")

    parser.add_argument("--skip_grpo", "--skip-grpo", dest="skip_grpo", action="store_true", help="Stage 1 SFT만 수행하고 Stage 2 GRPO 생략")
    parser.add_argument("--only_grpo", "--only-grpo", dest="only_grpo", action="store_true", help="기존 Stage 1 가중치에서 Stage 2 GRPO만 즉시 실행")
    parser.add_argument("--force_grpo", "--force-grpo", dest="force_grpo", action="store_true", help="Stage 1 수렴 게이트 조건에 관계없이 Stage 2 GRPO 강제 진입")
    parser.add_argument("--grpo_epochs", type=int, default=1, help="Stage 2 GRPO 에폭 수 (기본값: 1)")
    parser.add_argument("--grpo_sample_size", type=int, default=600, help="GRPO 에폭당 샘플링할 프롬프트 수 (기본값: 600)")
    parser.add_argument("--grpo_group_size", type=int, default=4, help="GRPO 프롬프트당 병렬 롤아웃 그룹 크기 G (기본값: 4)")
    parser.add_argument("--grpo_grad_accum", type=int, default=4, help="GRPO 그래디언트 누적 프롬프트 수 (기본값: 4)")
    parser.add_argument("--grpo_crop_src_frames", type=int, default=300, help="GRPO 롤아웃 최대 소스 프레임 수 (기본값: 300)")
    parser.add_argument("--grpo_max_tail_sec", type=float, default=5.0, help="GRPO 롤아웃 무음 꼬리 최대 길이(초)")
    parser.add_argument("--grpo_lr", type=float, default=1e-5, help="Stage 2 GRPO 학습률 (기본값: 1e-5)")
    parser.add_argument("--grpo_kl_coef", type=float, default=0.04, help="Stage 2 GRPO KL 페널티 계수 (기본값: 0.04)")
    parser.add_argument("--grpo_max_val_prompts", type=int, default=16, help="GRPO 검증 프롬프트 수")

    parser.add_argument("--lr_patience", type=int, default=300, help="코사인 스케줄러 내 손실 정체 시 추가 감쇠 인내 스텝")
    parser.add_argument("--lr_epoch_patience", type=int, default=1, help="에폭 정체 감쇠 인내 횟수")
    parser.add_argument("--lr_factor", type=float, default=0.5, help="정체 감지 시 학습률 감쇠 배율")
    parser.add_argument("--lr_min_ratio", type=float, default=0.02, help="최소 학습률 하한 비율")
    parser.add_argument("--lr_threshold", type=float, default=1e-3, help="개선 인정 최소 상대 변화율")
    parser.add_argument("--lr_cooldown", type=int, default=100, help="학습률 감쇠 후 유예 스텝 수")
    parser.add_argument("--no_grad_checkpointing", action="store_true", help="Gradient Checkpointing 비활성화")
    parser.add_argument("--no_bf16_weights", action="store_true", help="BF16 마스터 가중치 비활성화")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    return parser


def _run_stage1_sft(
    args: argparse.Namespace,
    device: torch.device,
    all_train_paths: Sequence[Path],
    val_paths: Sequence[Path],
    cp_dir: Path,
    final_save: Path,
    final_best: Path,
    sft_save: Path,
    sft_best: Path,
    sft_latest_cp: Path,
    decode_fn: Optional[Callable[[Sequence[int]], str]],
) -> Tuple[Path, dict[str, float]]:
    """5000개 비복원 샘플링, T4 배치 증강, 기존 최소 손실 보존 및 중단 위치 즉시 재개가 적용된 Stage 1 SFT를 수행합니다."""
    existing_disk_loss = min(
        read_existing_checkpoint_loss(final_save),
        read_existing_checkpoint_loss(final_best),
        read_existing_checkpoint_loss(sft_best),
        read_existing_checkpoint_loss(sft_save),
    )
    if math.isfinite(existing_disk_loss):
        print(f"[Loss Guard] 기존 저장된 가중치의 최소 손실 감지됨: {existing_disk_loss:.4f} (이 값보다 낮을 때만 갱신)")

    start_epoch = 1
    global_step = 0
    best_val_loss = existing_disk_loss
    seen_sim_bins: set[int] = set()
    used_file_names: set[str] = set()
    resumed_epoch_file_names: List[str] = []
    completed_batches_in_epoch = 0
    resumed_epoch_loss_sum = 0.0
    resume_opt_state = resume_sched_state = resume_scaler_state = None
    resume_optim_type: Optional[str] = None
    resume_llm_frozen: Optional[bool] = None
    last_metrics: dict[str, float] = {}

    resume_candidate: Optional[Path] = None
    for cand in (sft_latest_cp, sft_save, final_save):
        if cand.exists():
            try:
                peek = torch.load(cand, map_location="cpu", weights_only=True)
                if peek.get("stage") == "sft_stage1":
                    resume_candidate = cand
                    break
            except Exception:
                continue

    if resume_candidate is not None:
        print(f"[Stage 1 SFT] 체크포인트에서 진행 상태 자동 복원: {resume_candidate}")
        ckpt = torch.load(resume_candidate, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(ckpt["config"])
        model = EDarchModel(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        in_prog_ep = ckpt.get("in_progress_epoch")
        if in_prog_ep is not None and int(ckpt.get("completed_batches_in_epoch", 0)) > 0:
            start_epoch = int(in_prog_ep)
            completed_batches_in_epoch = int(ckpt.get("completed_batches_in_epoch", 0))
            resumed_epoch_loss_sum = float(ckpt.get("resumed_epoch_loss_sum", 0.0))
            resumed_epoch_file_names = list(ckpt.get("current_epoch_file_names", []))
        else:
            start_epoch = int(ckpt.get("epoch", 0)) + 1

        global_step = int(ckpt.get("global_step", 0))
        ckpt_best = float(ckpt.get("best_val_loss", float("inf")))
        best_val_loss = min(best_val_loss, ckpt_best)
        last_metrics = dict(ckpt.get("last_metrics", {}))
        for sb in ckpt.get("seen_sim_bins", []):
            seen_sim_bins.add(int(sb))
        for fn in ckpt.get("used_file_names", []):
            used_file_names.add(str(fn))
        resume_opt_state = ckpt.get("optimizer_state_dict")
        resume_optim_type = ckpt.get("optim_type")
        resume_sched_state = ckpt.get("scheduler_state_dict")
        resume_scaler_state = ckpt.get("scaler_state_dict")
        if "llm_backbone_frozen" in ckpt:
            resume_llm_frozen = bool(ckpt["llm_backbone_frozen"])
        del ckpt
    elif args.init_from is not None:
        if not args.init_from.exists():
            raise FileNotFoundError(f"--init_from 체크포인트를 찾을 수 없습니다: {args.init_from}")
        print(f"[Stage 1 SFT] 기존 체크포인트에서 초기 가중치 로드: {args.init_from}")
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(init_ckpt["config"])
        model = EDarchModel(cfg)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        del init_ckpt
    else:
        from libs.llm_backbone import load_edarch_pretrained

        model, _ = load_edarch_pretrained(
            llm_model_id=str(args.llm_backbone),
            whisper_model_id=str(args.src_audio_encoder),
            mimi_model_id=str(args.init_mimi_codebooks),
            num_codebooks_per_stream=args.num_codebooks,
            src_audio_chunk_frames=args.src_audio_chunk_frames,
        )
        cfg = model.cfg

    resolved_sp = discover_spm_tokenizer_path(
        args.sp_model, [args.src_loc, args.val_loc], prefer_hf=True
    )
    active_decode_fn = build_korean_decode_fn(resolved_sp, cfg) or decode_fn

    eff_batch_size, eff_grad_accum, eff_crop_frames, is_low_vram = resolve_t4_compatible_batch_plan(
        device=device,
        requested_batch_size=args.batch_size,
        requested_grad_accum=args.grad_accum_steps,
        requested_crop_frames=args.crop_frames,
        default_context_frames=cfg.context_frames,
    )
    if is_low_vram:
        print(
            f"[T4/저용량 VRAM 모드 활성화] micro_batch={eff_batch_size}, grad_accum={eff_grad_accum} "
            f"(유효 배치={eff_batch_size * eff_grad_accum}), crop_frames={eff_crop_frames}"
        )

    model = apply_bf16_master_weights_if_supported(
        model, device=device, enabled=(not args.no_bf16_weights or is_low_vram), tag="SFT"
    )
    if not args.no_grad_checkpointing or is_low_vram:
        model.set_gradient_checkpointing(True)

    eff_samples = min(len(all_train_paths), args.sample_size) if args.sample_size > 0 else len(all_train_paths)
    if start_epoch > args.epochs:
        print(f"[Stage 1 SFT] 이미 에폭 {start_epoch - 1}/{args.epochs}까지 모두 완료되어 있습니다.")
        best_p = sft_best if sft_best.exists() else (final_best if final_best.exists() else final_save)
        return best_p, last_metrics

    batches_per_epoch = max(1, math.ceil(eff_samples / eff_batch_size))
    updates_per_epoch = max(1, math.ceil(batches_per_epoch / eff_grad_accum))

    freeze_llm_epochs = max(0, int(args.freeze_llm_epochs))
    llm_lr_scale = float(args.llm_lr_scale)
    unfreeze_ae_layers = int(args.unfreeze_audio_encoder_layers)
    ae_lr_scale = float(args.audio_encoder_lr_scale)

    optim_type = resolve_optim_type(
        optim_arg="adamw",
        use_8bit_adam=is_low_vram,
        device=device,
        tag="SFT",
    )
    amp = resolve_amp_context(device=device, no_amp=False)

    def _build_sft_opt_and_sched(
        is_frozen: bool, stage_epochs: int
    ) -> Tuple[torch.optim.Optimizer, Any]:
        trainable_p, total_p = model.set_training_stage_freeze(
            freeze_llm=is_frozen,
            unfreeze_audio_encoder_layers=(0 if is_frozen else unfreeze_ae_layers),
            freeze_text_io=False,
        )
        stage_label = (
            "Stage 1a 어댑터/Depformer 워밍업 (LLM·Whisper 동결)"
            if is_frozen
            else f"Stage 1b 전체 SFT (LLM 차등 LR + Whisper 상위 {unfreeze_ae_layers}층)"
        )
        print(
            f"[SFT / {stage_label}] 학습 파라미터: {trainable_p / 1e6:.1f}M / {total_p / 1e6:.1f}M "
            f"(proj/dep_lr={args.lr:.2e}, llm_lr={args.lr * llm_lr_scale:.2e}, "
            f"whisper_lr={args.lr * ae_lr_scale:.2e})"
        )
        bb_ids = model.get_llm_backbone_param_ids(include_text_io=True)
        ae_ids = model.get_audio_encoder_param_ids()
        opt = build_optimizer(
            model=model,
            lr=args.lr,
            weight_decay=args.weight_decay,
            optim_type=optim_type,
            tag="SFT",
            backbone_param_ids=bb_ids,
            backbone_lr_scale=llm_lr_scale,
            audio_encoder_param_ids=ae_ids,
            audio_encoder_lr_scale=ae_lr_scale,
        )
        st_updates = updates_per_epoch * max(1, stage_epochs)
        st_warmup = max(10, min(250, int(st_updates * 0.05)))
        sched = build_warmup_cosine_scheduler(
            opt,
            total_updates=st_updates,
            warmup_steps=st_warmup,
            min_total_ratio=args.lr_min_ratio,
            mode="min",
            patience=args.lr_patience,
            epoch_patience=args.lr_epoch_patience,
            factor=args.lr_factor,
            threshold=args.lr_threshold,
            cooldown=args.lr_cooldown,
        )
        return opt, sched

    currently_frozen = start_epoch <= freeze_llm_epochs
    init_stage_epochs = (
        max(1, freeze_llm_epochs - start_epoch + 1)
        if currently_frozen
        else max(1, args.epochs - start_epoch + 1)
    )
    optimizer, scheduler = _build_sft_opt_and_sched(currently_frozen, init_stage_epochs)

    can_restore_opt = (resume_llm_frozen is None) or (resume_llm_frozen == currently_frozen)
    if resume_opt_state is not None and can_restore_opt:
        load_optimizer_state_safely(
            optimizer=optimizer,
            state_dict=resume_opt_state,
            saved_optim_type=resume_optim_type,
            current_optim_type=optim_type,
            tag="SFT",
        )
    elif resume_opt_state is not None:
        print("[Stage 1 SFT] LLM 동결 단계 전환 감지 -> 새 파라미터 그룹으로 옵티마이저/스케줄러를 초기화합니다.")
    del resume_opt_state
    if resume_sched_state is not None and can_restore_opt:
        scheduler.load_state_dict(resume_sched_state)
    del resume_sched_state
    if resume_scaler_state is not None and amp.scaler.is_enabled():
        amp.scaler.load_state_dict(resume_scaler_state)
    del resume_scaler_state

    file_by_name = {p.name: p for p in all_train_paths}
    val_dataloader: Optional[DataLoader] = None
    if val_paths:
        val_ds = PreprocessedPtDataset(
            data_dir=None,
            file_list=val_paths,
            crop_frames=eff_crop_frames,
            expected_total_streams=cfg.total_streams,
            text_card=cfg.text_card,
            audio_card=cfg.audio_card,
            default_sim_bin=cfg.num_speaker_sim_bins - 1,
            text_eos_id=cfg.text_eos_id,
            num_speaker_sim_bins=cfg.num_speaker_sim_bins,
            expected_mel_bins=cfg.src_audio_num_mels,
        )
        val_dataloader = DataLoader(
            val_ds,
            batch_size=eff_batch_size,
            shuffle=False,
            num_workers=max(0, min(2, args.num_workers)),
            pin_memory=(device.type == "cuda"),
            collate_fn=CollatePad(pad_value=cfg.zero_token_id),
        )

    preview_files = list(val_paths[: max(1, args.preview_samples)]) if val_paths else list(all_train_paths[: max(1, args.preview_samples)])

    def _build_sft_payloads(
        ep_done: int,
        in_prog_ep: Optional[int],
        done_batches: int,
        ep_loss_acc: float,
        cur_ep_names: Sequence[str],
        metrics_dict: dict[str, float],
    ) -> Tuple[dict[str, Any], dict[str, Any]]:
        default_sim_bin = max(seen_sim_bins) if seen_sim_bins else (cfg.num_speaker_sim_bins - 1)
        slim = {
            "config": asdict(cfg),
            "stage": "sft_stage1",
            "codec_type": "external_mimi",
            "llm_backbone_frozen": currently_frozen,
            "default_sim_bin": int(default_sim_bin),
            "seen_sim_bins": sorted(seen_sim_bins),
            "best_val_loss": best_val_loss,
            "model_state_dict": model.state_dict(),
            "epoch": ep_done,
            "in_progress_epoch": in_prog_ep,
            "completed_batches_in_epoch": done_batches,
            "resumed_epoch_loss_sum": ep_loss_acc,
            "current_epoch_file_names": list(cur_ep_names),
            "used_file_names": sorted(used_file_names),
            "global_step": global_step,
            "last_metrics": dict(metrics_dict),
        }
        full = {
            **slim,
            "optim_type": optim_type,
            "optimizer_state_dict": sanitize_optimizer_state_for_save(optimizer.state_dict()),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": amp.scaler.state_dict() if amp.scaler.is_enabled() else None,
        }
        return slim, full

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        _GLOBAL_PT_CACHE.clear()

        should_freeze = epoch <= freeze_llm_epochs
        if should_freeze != currently_frozen:
            currently_frozen = should_freeze
            rem_stage_epochs = max(1, args.epochs - epoch + 1)
            del optimizer, scheduler
            if device.type == "cuda":
                torch.cuda.empty_cache()
            optimizer, scheduler = _build_sft_opt_and_sched(currently_frozen, rem_stage_epochs)

        if epoch == start_epoch and completed_batches_in_epoch > 0 and resumed_epoch_file_names:
            epoch_paths = [file_by_name[n] for n in resumed_epoch_file_names if n in file_by_name]
            print(
                f"[Resume] Epoch {epoch}/{args.epochs} 중단 지점 복원: 배정된 {len(epoch_paths):,}개 파일 중 "
                f"완료된 {completed_batches_in_epoch}개 배치를 건너뛰고 즉시 재개합니다."
            )
        else:
            completed_batches_in_epoch = 0
            resumed_epoch_loss_sum = 0.0
            raw_chosen, used_file_names, fresh_c, overlap_c = select_non_overlapping_epoch_files(
                all_files=all_train_paths,
                sample_size=eff_samples,
                used_file_names=used_file_names,
                epoch=epoch,
                seed=args.seed,
            )
            epoch_paths = _bucket_sort_epoch_files(raw_chosen, eff_batch_size, args.seed + epoch)
            print(
                f"[Epoch {epoch}/{args.epochs} 샘플링] 총 {len(epoch_paths):,}개 파일 선택 "
                f"(신규 미사용={fresh_c:,}개, 마지막 구간 랜덤 재샘플링={overlap_c:,}개, "
                f"누적 사용 기록={len(used_file_names):,}/{len(all_train_paths):,}개)"
            )

        cur_ep_names = [p.name for p in epoch_paths]
        total_num_batches = max(1, math.ceil(len(epoch_paths) / eff_batch_size))
        skip_files_cnt = min(len(epoch_paths), completed_batches_in_epoch * eff_batch_size)
        remaining_paths = epoch_paths[skip_files_cnt:]

        epoch_ds = PreprocessedPtDataset(
            data_dir=None,
            file_list=remaining_paths,
            crop_frames=eff_crop_frames,
            expected_total_streams=cfg.total_streams,
            text_card=cfg.text_card,
            audio_card=cfg.audio_card,
            default_sim_bin=cfg.num_speaker_sim_bins - 1,
            text_eos_id=cfg.text_eos_id,
            num_speaker_sim_bins=cfg.num_speaker_sim_bins,
            random_crop_jitter=True,
            expected_mel_bins=cfg.src_audio_num_mels,
        )
        train_loader = DataLoader(
            epoch_ds,
            batch_size=eff_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=CollatePad(pad_value=cfg.zero_token_id),
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        full_accum_batches = (total_num_batches // eff_grad_accum) * eff_grad_accum
        epoch_loss = resumed_epoch_loss_sum
        num_steps = completed_batches_in_epoch
        accum_loss_sum, accum_loss_count = 0.0, 0

        for rel_step, raw_batch in enumerate(train_loader, start=1):
            codes, sim_bins, src_mel = _unpack_sft_batch(raw_batch)
            step = completed_batches_in_epoch + rel_step
            seen_sim_bins.update(int(x) for x in sim_bins.tolist())
            codes = codes.to(device, non_blocking=True)
            sim_bins = sim_bins.to(device, non_blocking=True)
            if src_mel is not None:
                src_mel = src_mel.to(device, non_blocking=True)
            is_last_batch = step >= total_num_batches
            accum_denom = (
                max(1, total_num_batches - full_accum_batches)
                if step > full_accum_batches
                else eff_grad_accum
            )

            metrics = forward_backward_with_oom_split(
                model=model,
                codes=codes,
                sim_bins=sim_bins,
                accum_denom=float(accum_denom),
                amp=amp,
                cfg_dropout=args.cfg_dropout,
                pad_text_weight=args.pad_text_weight,
                enable_batch_aug=True,
                src_mel=src_mel,
            )

            accum_loss_sum += metrics["loss"]
            accum_loss_count += 1
            epoch_loss += metrics["loss"]
            num_steps = step
            last_metrics = dict(metrics)

            if step % eff_grad_accum == 0 or is_last_batch:
                step_avg_loss = accum_loss_sum / max(1, accum_loss_count)
                accum_loss_sum, accum_loss_count = 0.0, 0
                if step_optimizer_with_clip(
                    model, optimizer, scheduler, amp.scaler, args.grad_clip, step_metric=step_avg_loss
                ):
                    global_step += 1
                    if args.save_every > 0 and global_step % args.save_every == 0 and not is_last_batch:
                        _, full_mid = _build_sft_payloads(
                            ep_done=max(0, epoch - 1),
                            in_prog_ep=epoch,
                            done_batches=step,
                            ep_loss_acc=epoch_loss,
                            cur_ep_names=cur_ep_names,
                            metrics_dict=last_metrics,
                        )
                        atomic_torch_save(full_mid, sft_latest_cp)
                        print(
                            f"  [Resume Save] 중간 진행 위치 저장 완료 (epoch={epoch}, batch={step}/{total_num_batches}, opt={global_step})"
                        )

            if rel_step == 1 or step % 20 == 0 or is_last_batch:
                cur_lr = optimizer.param_groups[0]["lr"]
                elapsed_min = (time.perf_counter() - ep_t0) / 60.0
                rem_batches = max(0, total_num_batches - step)
                eta_min = (elapsed_min / max(1, rel_step)) * rem_batches
                w_acc = metrics.get("word_acc", 0.0) * 100.0
                s_rate = metrics.get("speak_rate", 0.0) * 100.0
                print(
                    f"  [SFT Epoch {epoch}/{args.epochs} | Batch {step}/{total_num_batches} (opt={global_step})] "
                    f"loss={metrics['loss']:.4f} (text={metrics['text_loss']:.4f}, audio={metrics['audio_loss']:.4f}) "
                    f"word_acc={w_acc:.1f}% speak={s_rate:.1f}% lr={cur_lr:.2e} | 경과={elapsed_min:.1f}m, 남은시간={eta_min:.1f}m"
                )

        completed_batches_in_epoch = 0
        resumed_epoch_loss_sum = 0.0
        avg_loss = epoch_loss / max(1, num_steps)
        last_metrics["epoch_avg_loss"] = avg_loss
        epoch_monitor_loss, val_msg = avg_loss, ""
        if val_dataloader is not None:
            val_metrics = _evaluate_sft_validation(
                model, val_dataloader, device, amp, pad_text_weight=args.pad_text_weight
            )
            last_metrics.update(val_metrics)
            val_loss = val_metrics["val_loss"]
            epoch_monitor_loss = val_loss
            val_msg = (
                f" | val_loss={val_loss:.4f} (text={val_metrics['val_text_loss']:.4f}, "
                f"audio={val_metrics['val_audio_loss']:.4f}, word_acc={val_metrics['val_word_acc'] * 100.0:.1f}%, "
                f"speak={val_metrics['val_speak_rate'] * 100.0:.1f}%)"
            )

        scheduler.observe_epoch_metric(epoch_monitor_loss)
        print(
            f"[Stage 1 Epoch {epoch}/{args.epochs} 완료 ({(time.perf_counter() - ep_t0) / 60.0:.1f}분)] "
            f"avg_loss={avg_loss:.4f}{val_msg}"
        )

        if preview_files and args.preview_samples > 0:
            run_live_translation_preview(
                model=model,
                sample_paths=preview_files,
                cfg=cfg,
                device=device,
                amp=amp,
                decode_fn=active_decode_fn,
                max_samples=args.preview_samples,
                tag=f"Stage 1 Epoch {epoch}",
            )

        improved_loss = epoch_monitor_loss < best_val_loss
        if improved_loss:
            best_val_loss = epoch_monitor_loss

        slim_ep, full_ep = _build_sft_payloads(
            ep_done=epoch,
            in_prog_ep=None,
            done_batches=0,
            ep_loss_acc=0.0,
            cur_ep_names=[],
            metrics_dict=last_metrics,
        )
        atomic_torch_save(full_ep, sft_latest_cp)
        ep_file = cp_dir / f"EDarch_sft_epoch_{epoch:03d}.pt"
        atomic_torch_save(full_ep, ep_file)
        enforce_checkpoint_cache_limit(cp_dir, "EDarch_sft_epoch_*.pt", max_keep=MAX_CACHE_LIMIT)
        print(f"  -> [cp_loc] 에폭 {epoch} 체크포인트 저장됨 (캐시 최대 {MAX_CACHE_LIMIT}개 유지): {ep_file}")

        disk_loss_now = min(
            read_existing_checkpoint_loss(final_save),
            read_existing_checkpoint_loss(final_best),
            read_existing_checkpoint_loss(sft_best),
        )
        if improved_loss and epoch_monitor_loss <= disk_loss_now:
            atomic_torch_save(slim_ep, sft_save)
            atomic_torch_save(slim_ep, sft_best)
            atomic_torch_save(slim_ep, final_save)
            atomic_torch_save(slim_ep, final_best)
            print(
                f"  -> [save_loc 갱신] 현재 손실({epoch_monitor_loss:.4f})이 기존 최소 손실보다 작아 가중치를 갱신했습니다: {final_save}"
            )
        else:
            print(
                f"  -> [기존 저장본 유지] 기존 저장본의 손실({disk_loss_now:.4f})이 현재 손실({epoch_monitor_loss:.4f})보다 작아 기존 가중치를 유지합니다."
            )

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    best_out = sft_best if sft_best.exists() else (final_best if final_best.exists() else final_save)
    return best_out, last_metrics


def _run_stage2_grpo(
    args: argparse.Namespace,
    device: torch.device,
    sft_ckpt_path: Path,
    all_train_paths: Sequence[Path],
    val_paths: Sequence[Path],
    cp_dir: Path,
    final_save: Path,
    final_best: Path,
    decode_fn: Optional[Callable[[Sequence[int]], str]],
) -> None:
    """Stage 1 최적 가중치로부터 반복 억제형 Stage 2 GRPO를 수행하고 최대 5개 에폭 캐시를 유지합니다."""
    cpu_dev = torch.device("cpu")
    grpo_latest_cp = cp_dir / "EDarch_grpo_latest_ckpt.pt"
    grpo_best_cp = cp_dir / "EDarch_grpo_best_ckpt.pt"

    start_epoch, global_step, best_val_reward = 1, 0, float("-inf")
    used_grpo_names: set[str] = set()
    resume_opt_state = resume_sched_state = resume_scaler_state = None
    resume_optim_type: Optional[str] = None

    if grpo_latest_cp.exists():
        print(f"[Stage 2 GRPO] 기존 GRPO 체크포인트에서 자동 재개: {grpo_latest_cp}")
        ckpt = torch.load(grpo_latest_cp, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(ckpt["config"])
        default_sim_bin = int(ckpt.get("default_sim_bin", cfg.num_speaker_sim_bins - 1))
        best_val_reward = float(ckpt.get("best_val_reward", float("-inf")))
        policy_model = EDarchModel(cfg)
        policy_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        for fn in ckpt.get("used_file_names", []):
            used_grpo_names.add(str(fn))
        resume_opt_state = ckpt.get("optimizer_state_dict")
        resume_optim_type = ckpt.get("optim_type")
        resume_sched_state = ckpt.get("scheduler_state_dict")
        resume_scaler_state = ckpt.get("scaler_state_dict")
        del ckpt
    else:
        if not sft_ckpt_path.exists():
            raise FileNotFoundError(f"Stage 1 체크포인트를 찾을 수 없습니다: {sft_ckpt_path}")
        print(f"[Stage 2 GRPO] Stage 1 최적 가중치 로드: {sft_ckpt_path}")
        init_ckpt = torch.load(sft_ckpt_path, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(init_ckpt["config"])
        default_sim_bin = int(init_ckpt.get("default_sim_bin", cfg.num_speaker_sim_bins - 1))
        policy_model = EDarchModel(cfg)
        policy_model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        del init_ckpt

    grpo_sp = discover_spm_tokenizer_path(
        args.sp_model, [args.src_loc, args.val_loc], prefer_hf=True
    )
    decode_fn = build_korean_decode_fn(grpo_sp, cfg) or decode_fn

    _, _, _, is_low_vram = resolve_t4_compatible_batch_plan(
        device, args.grpo_group_size, args.grpo_grad_accum, args.grpo_crop_src_frames, cfg.context_frames
    )
    ref_dev = cpu_dev if is_low_vram else device
    ref_ckpt_src = sft_ckpt_path if sft_ckpt_path.exists() else grpo_latest_cp
    ref_ckpt = torch.load(ref_ckpt_src, map_location="cpu", weights_only=True)
    ref_model = EDarchModel(copy.deepcopy(cfg))
    ref_model.load_state_dict(ref_ckpt["model_state_dict"], strict=True)
    del ref_ckpt
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_dtype = torch.bfloat16 if (ref_dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    ref_model = ref_model.to(device=ref_dev, dtype=ref_dtype)

    policy_model = apply_bf16_master_weights_if_supported(
        policy_model, device=device, enabled=(not args.no_bf16_weights or is_low_vram), tag="GRPO"
    )
    if not args.no_grad_checkpointing or is_low_vram:
        policy_model.set_gradient_checkpointing(True)

    if start_epoch > args.grpo_epochs:
        print(f"[Stage 2 GRPO] 이미 에폭 {start_epoch - 1}/{args.grpo_epochs}까지 완료되어 있습니다.")
        return

    eff_group_size = min(args.grpo_group_size, 2) if is_low_vram else args.grpo_group_size
    eff_prompts = min(len(all_train_paths), max(1, args.grpo_sample_size))
    updates_per_epoch = max(1, math.ceil(eff_prompts / args.grpo_grad_accum))
    total_updates = updates_per_epoch * max(1, args.grpo_epochs)
    warmup_steps = max(5, int(total_updates * 0.05))

    optim_type = resolve_optim_type("adamw", use_8bit_adam=is_low_vram, device=device, tag="GRPO")
    optimizer = build_optimizer(
        model=policy_model, lr=args.grpo_lr, weight_decay=args.weight_decay, optim_type=optim_type, tag="GRPO"
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_updates=total_updates,
        warmup_steps=warmup_steps,
        min_total_ratio=args.lr_min_ratio,
        mode="max",
        patience=max(50, args.lr_patience // 2),
        epoch_patience=args.lr_epoch_patience,
        factor=args.lr_factor,
        threshold=args.lr_threshold,
        cooldown=max(20, args.lr_cooldown // 2),
    )
    amp = resolve_amp_context(device=device, no_amp=False)

    if resume_opt_state is not None:
        load_optimizer_state_safely(optimizer, resume_opt_state, resume_optim_type, optim_type, tag="GRPO")
        del resume_opt_state
    if resume_sched_state is not None:
        scheduler.load_state_dict(resume_sched_state)
        del resume_sched_state
    if resume_scaler_state is not None and amp.scaler.is_enabled():
        amp.scaler.load_state_dict(resume_scaler_state)
    del resume_scaler_state

    val_grpo_ds: Optional[GRPOPromptDataset] = None
    if val_paths:
        val_grpo_ds = GRPOPromptDataset(
            None, args.grpo_crop_src_frames, cfg, default_sim_bin, file_list=val_paths[: args.grpo_max_val_prompts]
        )
    preview_files = list(val_paths[: max(1, args.preview_samples)]) if val_paths else list(all_train_paths[: max(1, args.preview_samples)])

    def _save_grpo(
        ep_num: int, is_epoch_end: bool, is_best: bool, promote_to_final: bool, metrics_dict: dict[str, float]
    ) -> None:
        slim_payload = {
            "config": asdict(cfg), "stage": "grpo_stage2", "codec_type": "external_mimi",
            "default_sim_bin": default_sim_bin, "rollout_cfg_coef": 1.0, "best_val_reward": best_val_reward,
            "model_state_dict": policy_model.state_dict(), "epoch": ep_num,
            "used_file_names": sorted(used_grpo_names), "global_step": global_step, "last_metrics": dict(metrics_dict),
        }
        full_payload = {
            **slim_payload, "optim_type": optim_type,
            "optimizer_state_dict": sanitize_optimizer_state_for_save(optimizer.state_dict()),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": amp.scaler.state_dict() if amp.scaler.is_enabled() else None,
        }
        atomic_torch_save(full_payload, grpo_latest_cp)
        if is_epoch_end:
            ep_file = cp_dir / f"EDarch_grpo_epoch_{ep_num:03d}.pt"
            atomic_torch_save(full_payload, ep_file)
            enforce_checkpoint_cache_limit(cp_dir, "EDarch_grpo_epoch_*.pt", max_keep=MAX_CACHE_LIMIT)
            print(f"  -> [cp_loc / Stage 2] GRPO 에폭 {ep_num} 체크포인트 저장됨 (캐시 최대 {MAX_CACHE_LIMIT}개): {ep_file}")
        if is_best:
            atomic_torch_save(slim_payload, grpo_best_cp)
        if promote_to_final:
            atomic_torch_save(slim_payload, final_save)
            if is_best:
                atomic_torch_save(slim_payload, final_best)
            print(f"  -> [save_loc / Stage 2] 검증된 GRPO 가중치 저장됨: {final_save}")

    for epoch in range(start_epoch, args.grpo_epochs + 1):
        ep_t0 = time.perf_counter()
        _GLOBAL_PT_CACHE.clear()
        ep_files, used_grpo_names, _, _ = select_non_overlapping_epoch_files(
            all_train_paths, eff_prompts, used_grpo_names, 1000 + epoch, args.seed
        )
        prompt_ds = GRPOPromptDataset(None, args.grpo_crop_src_frames, cfg, default_sim_bin, file_list=ep_files)
        num_prompts = len(prompt_ds)
        epoch_stats: List[dict[str, float]] = []

        for win_start in range(0, num_prompts, args.grpo_grad_accum):
            win_end = min(num_prompts, win_start + args.grpo_grad_accum)
            accum_denom = win_end - win_start
            win_records = []
            win_r_stats: List[dict[str, float]] = []

            for p_idx in range(win_start, win_end):
                prompt = prompt_ds[p_idx]
                rollout = rollout_group_trajectories(
                    model=policy_model, prompt=prompt, group_size=eff_group_size,
                    max_tail_sec=args.grpo_max_tail_sec, rollout_cfg_coef=1.0,
                    temp_text=0.7, temp_audio=0.8, top_k_text=50, top_k_audio=250,
                    device=device, use_amp=amp.enabled, amp_dtype=amp.dtype,
                )
                _, advantages, r_stats = evaluate_rollout_group_rewards(
                    prompt=prompt, rollout=rollout, cfg=cfg, bleu_weight=1.0,
                    latency_weight=0.15, audio_weight=0.10, min_wait_frames=3, sp_decode_fn=decode_fn,
                )
                win_r_stats.append(r_stats)
                if float(advantages.abs().max().item()) < 1e-6:
                    continue

                roll_gpu = rollout.rollout_codes
                roll_mel_gpu = rollout.rollout_src_mel
                bins_gpu = torch.full((eff_group_size,), prompt.sim_bin, dtype=torch.long, device=device)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp.dtype, enabled=amp.enabled):
                        old_lp = _move_seq_lp(
                            policy_model.compute_token_log_probs(
                                roll_gpu, speaker_sim_bins=bins_gpu, temp_text=0.7, temp_audio=0.8,
                                top_k_text=50, top_k_audio=250, eos_suppress_steps=rollout.eos_suppress_steps,
                                cfg_coef=1.0, src_mel=roll_mel_gpu,
                            ),
                            cpu_dev,
                        )
                    ref_codes = roll_gpu.to(ref_dev, non_blocking=True)
                    ref_bins = bins_gpu.to(ref_dev, non_blocking=True)
                    ref_mel = roll_mel_gpu.to(ref_dev, non_blocking=True) if roll_mel_gpu is not None else None
                    with torch.amp.autocast(device_type=ref_dev.type, dtype=amp.dtype, enabled=(amp.enabled and ref_dev.type == "cuda")):
                        ref_lp = _move_seq_lp(
                            ref_model.compute_token_log_probs(
                                ref_codes, speaker_sim_bins=ref_bins, temp_text=0.7, temp_audio=0.8,
                                top_k_text=50, top_k_audio=250, eos_suppress_steps=rollout.eos_suppress_steps,
                                cfg_coef=1.0, src_mel=ref_mel,
                            ),
                            cpu_dev,
                        )
                win_records.append((
                    roll_gpu.detach().cpu(),
                    bins_gpu.detach().cpu(),
                    advantages.detach().cpu(),
                    old_lp,
                    ref_lp,
                    rollout.eos_suppress_steps,
                    roll_mel_gpu.detach().cpu() if roll_mel_gpu is not None else None,
                ))

            if not win_records:
                continue

            policy_model.train()
            optimizer.zero_grad(set_to_none=True)
            win_pg_stats: List[dict[str, float]] = []

            for codes_c, bins_c, adv_c, old_lp_c, ref_lp_c, sup_s, mel_c in win_records:
                mel_g = mel_c.to(device, non_blocking=True) if mel_c is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp.dtype, enabled=amp.enabled):
                    loss, pg_m = compute_grpo_loss(
                        policy_model=policy_model,
                        rollout_codes=codes_c.to(device, non_blocking=True),
                        sim_bins=bins_c.to(device, non_blocking=True),
                        advantages=adv_c.to(device, non_blocking=True),
                        old_lp=old_lp_c,
                        ref_lp=ref_lp_c,
                        clip_eps=0.2,
                        kl_coef=args.grpo_kl_coef,
                        audio_pg_weight=0.15,
                        temp_text=0.7,
                        temp_audio=0.8,
                        top_k_text=50,
                        top_k_audio=250,
                        eos_suppress_steps=sup_s,
                        cfg_coef=1.0,
                        src_mel=mel_g,
                    )
                    scaled = loss / float(accum_denom)
                (amp.scaler.scale(scaled) if amp.scaler.is_enabled() else scaled).backward()
                win_pg_stats.append(pg_m)

            merged = {**_average_metric_dicts(win_r_stats), **_average_metric_dicts(win_pg_stats)}
            if merged.get("text_kl", 0.0) > 1.5:
                optimizer.zero_grad(set_to_none=True)
                print(f"  [GRPO Safety] 과도한 정책 이탈(text_kl={merged['text_kl']:.3f} > 1.5) 감지로 해당 스텝 업데이트를 건너뜁니다.")
                continue

            if step_optimizer_with_clip(policy_model, optimizer, scheduler, amp.scaler, args.grad_clip, step_metric=merged.get("reward_mean", 0.0)):
                global_step += 1

            epoch_stats.append(merged)
            if global_step == 1 or global_step % 5 == 0 or win_end == num_prompts:
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [GRPO Epoch {epoch}/{args.grpo_epochs} | Prompt {win_end}/{num_prompts} (opt={global_step})] "
                    f"R={merged.get('reward_mean', 0.0):+.3f} BLEU={merged.get('bleu_mean', 0.0) * 100.0:.2f} "
                    f"LAAL={merged.get('laal_sec_mean', 0.0):.2f}s EOS={merged.get('eos_rate', 0.0) * 100.0:.0f}% "
                    f"KL={merged.get('text_kl', 0.0):.4f} lr={cur_lr:.2e}"
                )

        ep_avg = _average_metric_dicts(epoch_stats)
        mon_reward, val_msg, improved = ep_avg.get("reward_mean", 0.0), "", False
        mon_bleu = ep_avg.get("bleu_mean", 0.0)
        if val_grpo_ds is not None:
            val_m = _evaluate_grpo_validation(policy_model, val_grpo_ds, args.grpo_max_val_prompts, args, cfg, device, amp, decode_fn)
            ep_avg.update(val_m)
            mon_reward = val_m["val_reward_mean"]
            mon_bleu = val_m["val_bleu_mean"]
            val_msg = f" | val_R={mon_reward:+.3f} val_BLEU={mon_bleu * 100.0:.2f} val_LAAL={val_m['val_laal_sec_mean']:.2f}s"
            if mon_reward > best_val_reward:
                best_val_reward, improved = mon_reward, True
        elif mon_reward > best_val_reward:
            best_val_reward, improved = mon_reward, True

        scheduler.observe_epoch_metric(mon_reward)
        print(
            f"[Stage 2 GRPO Epoch {epoch}/{args.grpo_epochs} 완료 ({(time.perf_counter() - ep_t0) / 60.0:.1f}분)] "
            f"avg_R={ep_avg.get('reward_mean', 0.0):+.3f} avg_BLEU={ep_avg.get('bleu_mean', 0.0) * 100.0:.2f}{val_msg}"
        )

        if preview_files and args.preview_samples > 0:
            run_live_translation_preview(
                model=policy_model, sample_paths=preview_files, cfg=cfg, device=device,
                amp=amp, decode_fn=decode_fn, max_samples=args.preview_samples, tag=f"Stage 2 GRPO Epoch {epoch}",
            )

        safe_to_promote = mon_bleu >= 0.01 and ep_avg.get("text_kl", 0.0) <= 1.2 and ep_avg.get("eos_rate", 0.0) >= 0.05
        if not safe_to_promote:
            print(
                f"  [GRPO Gate] 현재 GRPO 지표(BLEU={mon_bleu * 100.0:.2f}, KL={ep_avg.get('text_kl', 0.0):.3f})가 "
                f"기준 미달이므로 최종 가중치({final_save.name})는 기존 Stage 1 최소 손실 가중치를 유지합니다."
            )
        _save_grpo(epoch, True, improved, safe_to_promote, ep_avg)


def main() -> None:
    """CLI 인자를 파싱하고 Stage 1 SFT부터 Stage 2 GRPO까지 검증 게이트와 함께 실행합니다."""
    parser = build_sampling_train_parser()
    args = parser.parse_args()
    ensure_venv_and_reexec(
        script_path=Path(__file__), venv_dir=args.venv_dir, torch_index_url=args.torch_index_url,
        cpu_only=args.cpu, reinstall=args.reinstall, no_venv=args.no_venv,
    )

    device = setup_device(cpu_only=args.cpu, seed=args.seed, tag="SamplingTrain")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    cp_dir, final_save, final_best, sft_save, sft_best, sft_latest_cp = _resolve_output_paths(args.cp_loc, args.save_loc)
    train_paths, val_paths = _resolve_train_and_val_files(args.src_loc, args.val_loc, args.max_val_samples, args.seed)

    sp_path = discover_spm_tokenizer_path(
        args.sp_model, [args.src_loc, args.val_loc], prefer_hf=True
    )
    decode_fn = None

    if not str(args.llm_backbone or "").strip() or not str(args.src_audio_encoder or "").strip() or not str(args.init_mimi_codebooks or "").strip():
        raise ValueError(
            "풀 사전학습 하이브리드 모드 전용입니다: --llm_backbone, --src_audio_encoder, --init_mimi_codebooks가 모두 필요합니다."
        )

    print("=" * 84)
    print(f"[SamplingTrain] 전체 학습 풀: {len(train_paths):,}개 | 검증 풀: {len(val_paths):,}개")
    print(
        f"[SamplingTrain] 실행 모드: 풀 사전학습 하이브리드 "
        f"(LLM={args.llm_backbone} + Whisper={args.src_audio_encoder} [{args.src_audio_chunk_frames * 80}ms] + Mimi={args.init_mimi_codebooks})"
    )
    print(
        f"[SamplingTrain] 2단계 전략: Stage 1a 동결={args.freeze_llm_epochs}에폭 -> "
        f"Stage 1b 차등 LR (LLM x{args.llm_lr_scale}, Whisper 상위 {args.unfreeze_audio_encoder_layers}층 x{args.audio_encoder_lr_scale})"
    )
    print(
        f"[SamplingTrain] Stage 1 SFT: 에폭당 비복원 {min(len(train_paths), args.sample_size):,}개 x {args.epochs}에폭 "
        f"(pad_weight={args.pad_text_weight:.2f}, 캐시 상한={MAX_CACHE_LIMIT}개)"
    )
    print(f"[SamplingTrain] 토크나이저 프리뷰: {sp_path if sp_path is not None else args.llm_backbone}")
    print(f"[SamplingTrain] 에폭별 체크포인트 폴더: {cp_dir} (최근 {MAX_CACHE_LIMIT}개 자동 캐싱)")
    print(f"[SamplingTrain] 최소 손실(Best) 가중치 : {final_save} (기존 저장본 손실이 더 작으면 기존 유지)")
    print("=" * 84)

    sft_metrics: dict[str, float] = {}
    if not args.only_grpo:
        sft_ckpt_for_grpo, sft_metrics = _run_stage1_sft(
            args, device, train_paths, val_paths, cp_dir, final_save, final_best, sft_save, sft_best, sft_latest_cp, decode_fn
        )
    else:
        sft_ckpt_for_grpo = sft_best if sft_best.exists() else (sft_save if sft_save.exists() else final_save)

    if not args.skip_grpo:
        sft_text_loss = float(sft_metrics.get("val_text_loss", sft_metrics.get("text_loss", 0.0)))
        sft_speak_rate = float(sft_metrics.get("val_speak_rate", sft_metrics.get("speak_rate", 1.0)))
        if not args.force_grpo and not args.only_grpo and (sft_text_loss > 4.2 or sft_speak_rate < 0.12):
            print(
                f"\n[Stage 2 GRPO 보류] Stage 1 텍스트 수렴도(text_loss={sft_text_loss:.3f}, "
                f"speak_rate={sft_speak_rate * 100.0:.1f}%)가 아직 강화학습 진입 기준(text_loss<=4.2, speak_rate>=12%)에 "
                f"도달하지 않아 Mode Collapse 방지를 위해 Stage 1 최소 손실 가중치({final_save})를 유지합니다."
            )
        else:
            _run_stage2_grpo(
                args, device, sft_ckpt_for_grpo, train_paths, val_paths, cp_dir, final_save, final_best, decode_fn
            )

    print(f"\n[All Done] 학습 파이프라인 완료! 최적 가중치: {final_save} (Stage 1 전용: {sft_best})")


if __name__ == "__main__":
    main()
