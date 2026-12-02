"""16GB VRAM 하드웨어 맞춤형 가상환경 자동 구축 및 2단계(SFT + GRPO) 통합 학습 스크립트."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from libs.config import (
    DEFAULT_MIMI_MODEL,
    DEFAULT_PRETRAINED_LLM,
    DEFAULT_SRC_AUDIO_ENCODER,
)
from libs.env import (
    PROJECT_DIR,
    add_env_cli_args,
    ensure_venv_and_reexec,
    get_default_checkpoint_path,
)


def _disable_windows_console_quick_edit() -> None:
    """Windows 터미널 마우스 클릭 시 QuickEdit 모드로 인해 장시간 학습이 멈추는 현상을 방지합니다."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        stdin_handle = kernel32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(stdin_handle, ctypes.byref(mode)):
            new_mode = (mode.value & ~0x0040) | 0x0080
            kernel32.SetConsoleMode(stdin_handle, new_mode)
    except Exception:
        pass


def _configure_16gb_cuda_allocator_env() -> None:
    """PyTorch 로드 이전에 16GB VRAM 단편화 억제를 위한 CUDA 메모리 할당자 환경변수를 설정합니다."""
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:128,garbage_collection_threshold:0.8",
    )


def _ensure_16gb_extra_packages(cpu_only: bool, reinstall: bool) -> None:
    """활성화된 가상환경 내부에 PagedAdamW8bit 구동용 bitsandbytes 패키지가 없으면 자동 설치합니다."""
    if cpu_only:
        return
    has_bnb = importlib.util.find_spec("bitsandbytes") is not None
    if has_bnb and not reinstall:
        return
    print("[Setup-16GB] 16GB VRAM 절약용 bitsandbytes(PagedAdamW8bit) 패키지를 가상환경에 설치합니다...")
    cmd = [sys.executable, "-m", "pip", "install"]
    if reinstall:
        cmd.append("--upgrade")
    cmd.append("bitsandbytes>=0.43.0")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(
            "[Setup-16GB] WARNING: bitsandbytes 자동 설치에 실패했습니다. "
            "가용 시 표준 AdamW + BF16/GradCheckpointing 조합으로 안전 폴백합니다."
        )


def _discover_default_dataset_dir() -> Optional[Path]:
    """명시적 데이터 경로 미지정 시 로컬 드라이브 및 Colab 기본 전처리 폴더를 순서대로 탐색합니다."""
    candidates = [
        Path("E:/preprocessed_edarch"),
        Path("D:/preprocessed_edarch"),
        Path("/content/preprocessed_edarch"),
        PROJECT_DIR / "preprocessed_edarch",
        PROJECT_DIR / "data_pt",
    ]
    for cand in candidates:
        try:
            if not cand.exists() or not cand.is_dir():
                continue
            train_sub = cand / "train"
            if train_sub.exists() and train_sub.is_dir():
                return cand
            with os.scandir(cand) as it:
                for entry in it:
                    if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".pt"):
                        return cand
        except OSError:
            continue
    return None


def build_train_16gb_parser() -> argparse.ArgumentParser:
    """16GB VRAM 환경에 최적화된 가상환경 부트스트랩 및 Stage 1·2 학습 CLI 파서를 생성합니다."""
    default_save = get_default_checkpoint_path()
    default_cp_dir = default_save.parent / "cache_16gb"
    default_workers = 0 if os.name == "nt" else 2

    parser = argparse.ArgumentParser(
        description="16GB VRAM 전용 가상환경 자동 구축 및 EDarch Stage 1(SFT) + Stage 2(GRPO) 학습 실행기"
    )
    add_env_cli_args(parser, include_seed=False)

    parser.add_argument(
        "--src_loc",
        "--src-loc",
        "--data-dir",
        dest="src_loc",
        type=Path,
        default=None,
        help="전처리된 .pt 데이터셋 루트 경로 (미지정 시 E:/preprocessed_edarch 등 자동 탐색)",
    )
    parser.add_argument(
        "--val_loc",
        "--val-loc",
        "--val-data-dir",
        dest="val_loc",
        type=Path,
        default=None,
        help="검증용 .pt 데이터셋 폴더 경로 (미지정 시 src_loc/val 자동 인식)",
    )
    parser.add_argument(
        "--cp_loc",
        "--cp-loc",
        dest="cp_loc",
        type=Path,
        default=default_cp_dir,
        help=f"에폭별 롤링 체크포인트 폴더 경로 (최대 5개 캐시 유지, 기본값: {default_cp_dir})",
    )
    parser.add_argument(
        "--save_loc",
        "--save-loc",
        "--save-path",
        dest="save_loc",
        type=Path,
        default=default_save,
        help=f"최소 손실(Best) 가중치 저장 파일 또는 폴더 경로 (기본값: {default_save})",
    )
    parser.add_argument(
        "--tokenizer",
        "--sp-model",
        dest="sp_model",
        type=Path,
        default=None,
        help="실시간 번역 프리뷰 및 GRPO BLEU 평가용 한국어 SentencePiece 모델(.model) 경로",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="실제 .pt 데이터셋 없이 합성 텐서로 16GB VRAM 학습 파이프라인을 즉시 스모크 테스트",
    )
    parser.add_argument(
        "--demo-steps",
        type=int,
        default=4,
        help="--demo 모드에서 에폭당 실행할 합성 배치 스텝 수 (기본값: 4)",
    )
    parser.add_argument(
        "--demo-frames",
        type=int,
        default=32,
        help="--demo 모드에서 사용할 합성 시퀀스 프레임 길이 (기본값: 32)",
    )

    parser.add_argument(
        "--stage",
        choices=("both", "sft", "grpo"),
        default="both",
        help="실행할 학습 단계 선택: both(SFT 후 수렴 시 GRPO), sft(Stage 1만), grpo(Stage 2만)",
    )
    parser.add_argument(
        "--skip_grpo",
        "--skip-grpo",
        dest="skip_grpo",
        action="store_true",
        help="Stage 1 SFT만 수행하고 Stage 2 GRPO 생략",
    )
    parser.add_argument(
        "--only_grpo",
        "--only-grpo",
        dest="only_grpo",
        action="store_true",
        help="기존 Stage 1 가중치를 불러와 Stage 2 GRPO만 실행",
    )
    parser.add_argument(
        "--force_grpo",
        "--force-grpo",
        dest="force_grpo",
        action="store_true",
        help="Stage 1 수렴 게이트 조건에 관계없이 Stage 2 GRPO 강제 진입",
    )

    parser.add_argument("--preset", choices=("1b", "2b"), default="1b", help="모델 프리셋 (16GB 권장: 1b)")
    parser.add_argument("--ko-vocab-size", type=int, default=32000, help="한국어 어휘 크기 (기본값: 32000)")

    # 사전학습 하이브리드 구조(laptop 가지)에서 sampling_train._run_stage1_sft 가 읽는 인자 — 기본값은 sampling_train.py 와 동일
    parser.add_argument("--llm_backbone", "--llm-backbone", dest="llm_backbone", type=str, default=DEFAULT_PRETRAINED_LLM, help=f"사전학습 영·한 LLM 백본 ID 또는 로컬 경로 (기본값: {DEFAULT_PRETRAINED_LLM})")
    parser.add_argument("--src_audio_encoder", "--src-audio-encoder", dest="src_audio_encoder", type=str, default=DEFAULT_SRC_AUDIO_ENCODER, help=f"Block-Causal Whisper 인코더 ID 또는 경로 (기본값: {DEFAULT_SRC_AUDIO_ENCODER})")
    parser.add_argument("--init_mimi_codebooks", "--init-mimi-codebooks", dest="init_mimi_codebooks", type=str, default=DEFAULT_MIMI_MODEL, help=f"타깃 한국어 audio_embs 초기화용 Mimi 모델 ID (기본값: {DEFAULT_MIMI_MODEL})")
    parser.add_argument("--num_codebooks", "--num-codebooks", dest="num_codebooks", type=int, choices=(8, 16), default=8, help="타깃 한국어 Mimi 코드북 수 Q (기본값: 8)")
    parser.add_argument("--init_from", "--init-from", dest="init_from", type=Path, default=None, help="기존 EDarch 체크포인트에서 가중치 초기화")
    parser.add_argument("--freeze_llm_epochs", "--freeze-llm-epochs", dest="freeze_llm_epochs", type=int, default=1, help="Stage 1a 동안 LLM·Whisper를 동결할 에폭 수 (기본값: 1)")
    parser.add_argument("--llm_lr_scale", "--llm-lr-scale", dest="llm_lr_scale", type=float, default=0.15, help="LLM 백본 차등 학습률 배율 (기본값: 0.15)")
    parser.add_argument("--src_audio_chunk_frames", "--src-audio-chunk-frames", dest="src_audio_chunk_frames", type=int, default=4, help="Whisper 청크 크기(12.5Hz 프레임 수, 기본값: 4 = 320ms)")
    parser.add_argument("--unfreeze_audio_encoder_layers", "--unfreeze-audio-encoder-layers", dest="unfreeze_audio_encoder_layers", type=int, default=2, help="Stage 1b 때 미세조정할 Whisper 상위 층 수 (기본값: 2)")
    parser.add_argument("--audio_encoder_lr_scale", "--audio-encoder-lr-scale", dest="audio_encoder_lr_scale", type=float, default=0.05, help="Whisper 미세조정 층 차등 학습률 배율 (기본값: 0.05)")
    parser.add_argument(
        "--sample_size",
        "--sample-size",
        dest="sample_size",
        type=int,
        default=5000,
        help="에폭당 비복원 추출로 학습할 .pt 파일 수 (기본값: 5000)",
    )
    parser.add_argument("--max_val_samples", "--max-val-samples", dest="max_val_samples", type=int, default=500, help="최대 검증 샘플 수 (기본값: 500)")
    parser.add_argument("--crop_frames", "--crop-frames", dest="crop_frames", type=int, default=450, help="16GB VRAM 안전 최대 프레임 길이 (기본값: 450, 약 36초)")
    parser.add_argument("--epochs", type=int, default=10, help="Stage 1 SFT 총 에폭 수 (기본값: 10)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=1, help="16GB VRAM 마이크로 배치 크기 (기본값: 1, OOM 자동 분할 지원)")
    parser.add_argument("--grad_accum_steps", "--grad-accum-steps", dest="grad_accum_steps", type=int, default=16, help="그래디언트 누적 스텝 (기본값: 16, 유효 배치=16)")
    parser.add_argument("--num_workers", "--num-workers", dest="num_workers", type=int, default=default_workers, help=f"DataLoader 워커 수 (기본값: {default_workers})")
    parser.add_argument("--lr", type=float, default=2e-4, help="Stage 1 코사인 스케줄러 최대 학습률 (기본값: 2e-4)")
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=0.01, help="Weight decay (기본값: 0.01)")
    parser.add_argument("--grad_clip", "--grad-clip", dest="grad_clip", type=float, default=1.0, help="그래디언트 클리핑 노름 (기본값: 1.0)")
    parser.add_argument("--cfg_dropout", "--cfg-dropout", dest="cfg_dropout", type=float, default=0.1, help="CFG 조건 드롭아웃 확률 (기본값: 0.1)")
    parser.add_argument("--pad_text_weight", "--pad-text-weight", dest="pad_text_weight", type=float, default=0.10, help="침묵 PAD(3) 토큰 손실 가중치 비율 (기본값: 0.10)")
    parser.add_argument("--preview_samples", "--preview-samples", dest="preview_samples", type=int, default=2, help="에폭 종료 시 실시간 번역 프리뷰 출력 샘플 수 (기본값: 2)")
    parser.add_argument("--save_every", "--save-every", dest="save_every", type=int, default=100, help="에폭 중간 체크포인트 저장 옵티마이저 스텝 주기 (기본값: 100)")

    parser.add_argument("--grpo_epochs", "--grpo-epochs", dest="grpo_epochs", type=int, default=1, help="Stage 2 GRPO 에폭 수 (기본값: 1)")
    parser.add_argument("--grpo_sample_size", "--grpo-sample-size", dest="grpo_sample_size", type=int, default=600, help="GRPO 에폭당 프롬프트 샘플 수 (기본값: 600)")
    parser.add_argument("--grpo_group_size", "--grpo-group-size", dest="grpo_group_size", type=int, default=2, help="16GB VRAM용 GRPO 그룹 롤아웃 크기 G (기본값: 2)")
    parser.add_argument("--grpo_grad_accum", "--grpo-grad-accum", dest="grpo_grad_accum", type=int, default=8, help="16GB VRAM용 GRPO 그래디언트 누적 프롬프트 수 (기본값: 8)")
    parser.add_argument("--grpo_crop_src_frames", "--grpo-crop-src-frames", dest="grpo_crop_src_frames", type=int, default=300, help="GRPO 최대 소스 프레임 길이 (기본값: 300)")
    parser.add_argument("--grpo_max_tail_sec", "--grpo-max-tail-sec", dest="grpo_max_tail_sec", type=float, default=5.0, help="GRPO 무음 꼬리 최대 시간(초) (기본값: 5.0)")
    parser.add_argument("--grpo_lr", "--grpo-lr", dest="grpo_lr", type=float, default=1e-5, help="Stage 2 GRPO 학습률 (기본값: 1e-5)")
    parser.add_argument("--grpo_kl_coef", "--grpo-kl-coef", dest="grpo_kl_coef", type=float, default=0.04, help="Stage 2 GRPO KL 페널티 계수 (기본값: 0.04)")
    parser.add_argument("--grpo_max_val_prompts", "--grpo-max-val-prompts", dest="grpo_max_val_prompts", type=int, default=16, help="GRPO 검증 프롬프트 수 (기본값: 16)")

    parser.add_argument("--lr_patience", "--lr-patience", dest="lr_patience", type=int, default=300, help="코사인 스케줄러 내 정체 감지 추가 감쇠 인내 스텝 (기본값: 300)")
    parser.add_argument("--lr_epoch_patience", "--lr-epoch-patience", dest="lr_epoch_patience", type=int, default=1, help="에폭 손실 정체 시 추가 감쇠 인내 에폭 수 (기본값: 1)")
    parser.add_argument("--lr_factor", "--lr-factor", dest="lr_factor", type=float, default=0.5, help="정체 감지 시 학습률 감쇠 비율 (기본값: 0.5)")
    parser.add_argument("--lr_min_ratio", "--lr-min-ratio", dest="lr_min_ratio", type=float, default=0.02, help="최소 학습률 하한 비율 (기본값: 0.02)")
    parser.add_argument("--lr_threshold", "--lr-threshold", dest="lr_threshold", type=float, default=1e-3, help="개선 인정 최소 상대 변화율 (기본값: 1e-3)")
    parser.add_argument("--lr_cooldown", "--lr-cooldown", dest="lr_cooldown", type=int, default=100, help="학습률 감쇠 직후 유예 스텝 수 (기본값: 100)")

    parser.add_argument("--no_grad_checkpointing", "--no-grad-checkpointing", dest="no_grad_checkpointing", action="store_true", help="Gradient Checkpointing 비활성화 (16GB에서는 기본 활성)")
    parser.add_argument("--no_bf16_weights", "--no-bf16-weights", dest="no_bf16_weights", action="store_true", help="BF16 마스터 가중치 비활성화 (지원 GPU에서는 기본 활성)")
    parser.add_argument("--train_on_source_audio", "--train-on-source-audio", dest="train_on_source_audio", action="store_true", help="소스 오디오 보조 손실 활성화 (비활성 시 파라미터 1.77B -> 1.40B 절감)")
    parser.add_argument("--vram-limit-gb", type=float, default=None, help="대용량 GPU에서 16GB 환경을 시뮬레이션할 때 프로세스당 VRAM 상한(GB) 강제 지정")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드 (기본값: 42)")
    return parser


def _normalize_stage_flags(args: argparse.Namespace) -> None:
    """`--stage` 선택값과 `--skip_grpo`·`--only_grpo` 플래그를 일관되게 동기화합니다."""
    if args.stage == "sft":
        args.skip_grpo = True
        args.only_grpo = False
    elif args.stage == "grpo":
        args.only_grpo = True
        args.skip_grpo = False


def _print_16gb_hardware_banner(device, args: argparse.Namespace) -> None:
    """현재 GPU의 전체·가용 VRAM 용량과 적용된 16GB 메모리 최적화 구성을 출력합니다."""
    import torch

    print("=" * 84)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        total_gb = float(props.total_memory) / (1024.0**3)
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            free_gb = float(free_b) / (1024.0**3)
            vram_info = f"총 {total_gb:.2f} GiB (현재 가용 {free_gb:.2f} GiB)"
        except Exception:
            vram_info = f"총 {total_gb:.2f} GiB"
        bf16_ok = torch.cuda.is_bf16_supported()
        prec_label = (
            "BF16 마스터 가중치 + BF16 Autocast"
            if (bf16_ok and not args.no_bf16_weights)
            else "FP32 마스터 가중치 + FP16 GradScaler AMP"
        )
        print(f"[16GB-Trainer] GPU: {props.name} | VRAM: {vram_info}")
        print(f"[16GB-Trainer] 정밀도 전략: {prec_label}")
    else:
        print("[16GB-Trainer] 실행 디바이스: CPU 전용 모드")

    gc_label = "OFF" if args.no_grad_checkpointing else "ON"
    opt_label = "AdamW8bit (Windows WDDM 최적화)" if os.name == "nt" else "PagedAdamW8bit"
    print(f"[16GB-Trainer] 메모리 최적화: {opt_label} | GradCheckpointing={gc_label}")
    print(
        f"[16GB-Trainer] 사전학습 구성: LLM={args.llm_backbone} + Whisper={args.src_audio_encoder} "
        f"+ Mimi={args.init_mimi_codebooks} (Q={args.num_codebooks})"
    )
    print(
        f"[16GB-Trainer] SFT 배치 플랜: micro_batch={args.batch_size}, grad_accum={args.grad_accum_steps} "
        f"(유효 배치={args.batch_size * args.grad_accum_steps}), crop_frames={args.crop_frames}, "
        f"workers={args.num_workers}"
    )
    print("=" * 84)


def _run_demo_16gb_pipeline(args: argparse.Namespace, device) -> None:
    """실제 데이터셋 없이 합성 데이터로 Stage 1 SFT 및 선택적 Stage 2 GRPO를 16GB 설정으로 검증합니다."""
    import torch

    from libs.cli import build_grpo_parser, build_train_parser
    from libs.env import get_default_grpo_checkpoint_path
    from libs.grpo import run_grpo_training
    from libs.training import run_sft_training

    save_path = (
        args.save_loc
        if args.save_loc.suffix.lower() == ".pt"
        else (args.save_loc / "EDarch_demo_16gb_ckpt.pt")
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.only_grpo:
        sft_ns = build_train_parser().parse_args([])
        sft_ns.cpu = args.cpu
        sft_ns.data_dir = None
        sft_ns.val_data_dir = None
        sft_ns.sp_model = args.sp_model
        sft_ns.sample_size = args.sample_size
        sft_ns.preview_samples = 0
        sft_ns.pad_text_weight = args.pad_text_weight
        sft_ns.crop_frames = min(args.crop_frames, args.demo_frames)
        sft_ns.ko_vocab_size = args.ko_vocab_size
        sft_ns.no_source_audio_loss = not args.train_on_source_audio
        sft_ns.grad_checkpointing = not args.no_grad_checkpointing
        sft_ns.preset = args.preset
        sft_ns.epochs = args.epochs
        sft_ns.steps_per_epoch = max(1, args.demo_steps)
        sft_ns.batch_size = args.batch_size
        sft_ns.grad_accum_steps = max(1, min(args.grad_accum_steps, args.demo_steps))
        sft_ns.num_workers = 0
        sft_ns.num_frames = max(8, args.demo_frames)
        sft_ns.lr = args.lr
        sft_ns.weight_decay = args.weight_decay
        sft_ns.optim = "adamw"
        sft_ns.use_8bit_adam = True
        sft_ns.bf16_weights = not args.no_bf16_weights
        sft_ns.warmup_steps = 1
        sft_ns.grad_clip = args.grad_clip
        sft_ns.cfg_dropout = args.cfg_dropout
        sft_ns.save_every = args.save_every
        sft_ns.save_path = save_path
        sft_ns.seed = args.seed
        run_sft_training(sft_ns)

    if not args.skip_grpo:
        grpo_save = (
            save_path.with_name(f"{save_path.stem}_grpo{save_path.suffix}")
            if save_path != get_default_checkpoint_path()
            else get_default_grpo_checkpoint_path()
        )
        grpo_ns = build_grpo_parser().parse_args([])
        grpo_ns.cpu = args.cpu
        grpo_ns.init_from = save_path
        grpo_ns.save_path = grpo_save
        grpo_ns.data_dir = None
        grpo_ns.val_data_dir = None
        grpo_ns.sp_model = args.sp_model
        grpo_ns.crop_src_frames = min(args.grpo_crop_src_frames, args.demo_frames)
        grpo_ns.preset = args.preset
        grpo_ns.ko_vocab_size = args.ko_vocab_size
        grpo_ns.grad_checkpointing = not args.no_grad_checkpointing
        grpo_ns.group_size = min(2, args.grpo_group_size)
        grpo_ns.max_tail_sec = min(1.0, args.grpo_max_tail_sec)
        grpo_ns.kl_coef = args.grpo_kl_coef
        grpo_ns.ref_device = "cpu"
        grpo_ns.epochs = args.grpo_epochs
        grpo_ns.steps_per_epoch = max(1, min(2, args.demo_steps))
        grpo_ns.demo_src_frames = max(8, min(16, args.demo_frames))
        grpo_ns.grad_accum_steps = 1
        grpo_ns.lr = args.grpo_lr
        grpo_ns.weight_decay = args.weight_decay
        grpo_ns.optim = "adamw"
        grpo_ns.use_8bit_adam = True
        grpo_ns.bf16_weights = not args.no_bf16_weights
        grpo_ns.warmup_steps = 1
        grpo_ns.grad_clip = args.grad_clip
        grpo_ns.save_every = args.save_every
        grpo_ns.seed = args.seed
        run_grpo_training(grpo_ns)

    if device.type == "cuda":
        peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
        print(f"[16GB-Demo] 피크 할당 VRAM: {peak_gb:.2f} GiB | 저장 경로: {save_path}")


def _run_dataset_16gb_pipeline(args: argparse.Namespace) -> None:
    """전처리된 `.pt` 데이터셋을 사용하여 16GB VRAM 맞춤형 Stage 1 SFT + Stage 2 GRPO 파이프라인을 구동합니다."""
    import torch

    from libs.env import setup_device
    from libs.training import (
        MAX_CACHE_LIMIT,
        discover_spm_tokenizer_path,
    )
    from sampling_train import (
        _resolve_output_paths,
        _resolve_train_and_val_files,
        _run_stage1_sft,
        _run_stage2_grpo,
    )

    device = setup_device(cpu_only=args.cpu, seed=args.seed, tag="Train16GB")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        if args.vram_limit_gb is not None and args.vram_limit_gb > 0:
            total_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
            fraction = min(1.0, max(0.1, float(args.vram_limit_gb) / total_gb))
            torch.cuda.set_per_process_memory_fraction(fraction, device=device)

    _print_16gb_hardware_banner(device, args)

    if args.demo:
        _run_demo_16gb_pipeline(args, device)
        return

    if args.src_loc is None:
        discovered = _discover_default_dataset_dir()
        if discovered is None:
            raise FileNotFoundError(
                "전처리된 .pt 데이터셋 폴더를 자동 탐색하지 못했습니다. "
                "`--src-loc <전처리_폴더_경로>`를 지정하거나 하드웨어 점검용 `--demo` 옵션을 사용하세요."
            )
        args.src_loc = discovered
        print(f"[16GB-Trainer] 전처리 데이터셋 경로 자동 감지됨: {args.src_loc}")

    cp_dir, final_save, final_best, sft_save, sft_best, sft_latest_cp = _resolve_output_paths(
        args.cp_loc, args.save_loc
    )
    train_paths, val_paths = _resolve_train_and_val_files(
        args.src_loc, args.val_loc, args.max_val_samples, args.seed
    )

    # 사전학습 하이브리드 구조에는 1b/2b 프리셋이 없음 — sampling_train.py 본체와 같은 방식으로 토크나이저만 찾고,
    # 번역 프리뷰 디코더는 _run_stage1_sft 가 실제 모델 cfg 로 직접 만든다.
    sp_path = discover_spm_tokenizer_path(args.sp_model, [args.src_loc, args.val_loc], prefer_hf=True)
    decode_fn = None

    print(f"[16GB-Trainer] 전체 학습 풀: {len(train_paths):,}개 | 검증 풀: {len(val_paths):,}개")
    print(
        f"[16GB-Trainer] Stage 1 SFT: 에폭당 비복원 {min(len(train_paths), args.sample_size):,}개 x {args.epochs}에폭 "
        f"(pad_weight={args.pad_text_weight:.2f}, 롤링 캐시 상한={MAX_CACHE_LIMIT}개)"
    )
    print(f"[16GB-Trainer] 토크나이저: {sp_path if sp_path is not None else '미연결 (토큰 ID 출력)'}")
    print(f"[16GB-Trainer] 에폭 캐시 폴더: {cp_dir}")
    print(f"[16GB-Trainer] 최적 가중치 경로: {final_save}")
    print("=" * 84)

    sft_metrics: dict[str, float] = {}
    if not args.only_grpo:
        sft_ckpt_for_grpo, sft_metrics = _run_stage1_sft(
            args,
            device,
            train_paths,
            val_paths,
            cp_dir,
            final_save,
            final_best,
            sft_save,
            sft_best,
            sft_latest_cp,
            decode_fn,
        )
    else:
        sft_ckpt_for_grpo = (
            sft_best if sft_best.exists() else (sft_save if sft_save.exists() else final_save)
        )

    if not args.skip_grpo:
        sft_text_loss = float(sft_metrics.get("val_text_loss", sft_metrics.get("text_loss", 0.0)))
        sft_speak_rate = float(sft_metrics.get("val_speak_rate", sft_metrics.get("speak_rate", 1.0)))
        if (
            not args.force_grpo
            and not args.only_grpo
            and (sft_text_loss > 4.2 or sft_speak_rate < 0.12)
        ):
            print(
                f"\n[Stage 2 GRPO 보류] Stage 1 수렴 지표(text_loss={sft_text_loss:.3f}, "
                f"speak_rate={sft_speak_rate * 100.0:.1f}%)가 진입 기준(text_loss<=4.2, speak_rate>=12%)에 "
                f"도달하지 않아 Mode Collapse 방지를 위해 Stage 1 최적 가중치({final_save})를 유지합니다."
            )
        else:
            _run_stage2_grpo(
                args,
                device,
                sft_ckpt_for_grpo,
                train_paths,
                val_paths,
                cp_dir,
                final_save,
                final_best,
                decode_fn,
            )

    if device.type == "cuda":
        peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
        print(f"[16GB-Trainer] 전체 학습 중 최대 할당 VRAM: {peak_gb:.2f} GiB")
    print(f"\n[All Done] 16GB VRAM 학습 파이프라인 완료! 최적 가중치: {final_save} (Stage 1 전용: {sft_best})")


def _graceful_cuda_shutdown() -> None:
    """모든 체크포인트 저장 완료 후 CUDA 스트림 동기화 및 표준 입출력 버퍼 플러시를 수행합니다."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()


def main() -> None:
    """가상환경 자동 구축·재실행 및 bitsandbytes 점검을 마친 뒤 16GB 학습 파이프라인을 시작합니다."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    _disable_windows_console_quick_edit()
    _configure_16gb_cuda_allocator_env()

    parser = build_train_16gb_parser()
    args = parser.parse_args()
    _normalize_stage_flags(args)
    if args.demo:
        # laptop 가지의 사전학습 하이브리드 구조는 libs.training / libs.grpo 에서 합성 데이터 학습을 없앴다(--data-dir 필수).
        parser.error(
            "--demo(합성 데이터) 모드는 현재 사전학습 하이브리드 구조에서 지원되지 않습니다. "
            "--src-loc 로 전처리된 .pt 데이터 폴더를 지정하세요."
        )

    ensure_venv_and_reexec(
        script_path=Path(__file__),
        venv_dir=args.venv_dir,
        torch_index_url=args.torch_index_url,
        cpu_only=args.cpu,
        reinstall=args.reinstall,
        no_venv=args.no_venv,
    )
    _ensure_16gb_extra_packages(cpu_only=args.cpu, reinstall=args.reinstall)
    _run_dataset_16gb_pipeline(args)
    _graceful_cuda_shutdown()


if __name__ == "__main__":
    main()
