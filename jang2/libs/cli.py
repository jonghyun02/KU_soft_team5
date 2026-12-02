"""가상환경 부트스트랩 이전에 동작하는 순수 표준 라이브러리 기반 CLI 인자 파서 빌더 모듈."""

from __future__ import annotations

import argparse
from pathlib import Path

from libs.config import (
    DEFAULT_MIMI_MODEL,
    DEFAULT_PRETRAINED_LLM,
    DEFAULT_SRC_AUDIO_ENCODER,
)
from libs.env import (
    PROJECT_DIR,
    add_env_cli_args,
    get_default_checkpoint_path,
    get_default_grpo_checkpoint_path,
)


def build_preprocess_datasets_parser() -> argparse.ArgumentParser:
    """AI-Hub 71693·71379 표준 Training/Validation 분할 일괄 전처리용 ArgumentParser를 반환합니다."""
    parser = argparse.ArgumentParser(
        description="AI-Hub 71693(학술대회) & 71379(방송콘텐츠) Whisper+LLM+Mimi .pt 일괄 전처리 스크립트"
    )
    add_env_cli_args(parser, include_seed=True)

    parser.add_argument(
        "--dir-71693",
        type=Path,
        default=Path(r"D:\data"),
        help="AI-Hub 71693 데이터셋 루트 경로 (기본값: D:\\data)",
    )
    parser.add_argument(
        "--dir-71379",
        type=Path,
        default=Path(r"D:\data2"),
        help="AI-Hub 71379 데이터셋 루트 경로 (기본값: D:\\data2)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"E:\preprocessed_edarch"),
        help="전처리된 train/val .pt 및 edarch_tokenizer.json 저장 루트 경로",
    )
    parser.add_argument(
        "--splits",
        choices=("both", "train", "val"),
        default="both",
        help="전처리할 데이터 분할 선택 (기본값: both -> train 및 val 분리 저장)",
    )
    parser.add_argument("--only-71379", action="store_true", help="71379(실제 한/영 음성 쌍)만 단독 전처리")
    parser.add_argument("--only-71693", action="store_true", help="71693(국제학술대회)만 단독 전처리")
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="71379 방송 카테고리 필터 (예: 교양 다큐 인터뷰 연예공연 영화드라마 예능오락)",
    )
    parser.add_argument(
        "--en-accent-71379",
        choices=("all", "us", "uk"),
        default="all",
        help="71379 영어 억양 필터 (기본값: all)",
    )
    parser.add_argument(
        "--real-pair-sim-bin",
        type=int,
        default=None,
        help="WavLM 미사용 시 71379 실제 이종 화자 쌍에 강제할 sim_bin(0..4)",
    )

    parser.add_argument(
        "--num-codebooks",
        type=int,
        choices=(8, 16),
        default=8,
        help="타깃 한국어 Mimi 오디오 코드북 개수 Q (기본값: 8)",
    )
    parser.add_argument(
        "--hf-tokenizer",
        type=str,
        default=DEFAULT_PRETRAINED_LLM,
        help=f"사전학습 영·한 LLM 토크나이저 ID 또는 로컬 경로 (기본값: {DEFAULT_PRETRAINED_LLM})",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="로컬 edarch_tokenizer.json 또는 HF 토크나이저 디렉터리 경로 (지정 시 --hf-tokenizer 대신 사용)",
    )
    parser.add_argument("--no-mt-fallback", action="store_true", help="MTPE 누락 시 기계번역(MT) 대체 비활성화")

    parser.add_argument(
        "--mimi-model",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"타깃 한국어 음성 인코딩용 사전학습 Mimi 코덱 ID 또는 로컬 경로 (기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument(
        "--src-audio-encoder",
        type=str,
        default=DEFAULT_SRC_AUDIO_ENCODER,
        help=f"소스 영어 Log-Mel 규격 기준 Whisper 모델 ID (기본값: {DEFAULT_SRC_AUDIO_ENCODER})",
    )
    parser.add_argument(
        "--whisper-num-mels",
        type=int,
        default=None,
        help="Whisper Log-Mel 채널 수 직접 지정 (미지정 시 --src-audio-encoder 설정 자동 조회: small/medium=80, large-v3-turbo=128)",
    )
    parser.add_argument(
        "--ko-mode-71693",
        choices=("mms", "text-only", "edge-tts", "skip"),
        default="mms",
        help="71693 처리 모드: mms(기본값), text-only(타깃 오디오 -1 마스킹), edge-tts, skip",
    )
    parser.add_argument("--mms-tts-model", type=str, default="facebook/mms-tts-kor", help="MMS VITS 모델 ID")
    parser.add_argument("--hooks-module", type=str, default=None, help="커스텀 zero_shot_ko_tts_fn 훅 모듈명")

    parser.add_argument(
        "--align-mode",
        choices=("auto", "energy", "ctc", "whisper", "uniform"),
        default="energy",
        help="Inner Monologue 한국어 텍스트-오디오 정렬 방식 (기본값: energy)",
    )
    parser.add_argument("--ctc-align-model", type=str, default=None, help="한국어 CTC 정렬 모델 ID")
    parser.add_argument("--whisper-align-model", type=str, default=None, help="Whisper 정렬 모델 ID")
    parser.add_argument("--wavlm-model", type=str, default=None, help="WavLM 화자 유사도 모델 ID")
    parser.add_argument("--monologue-lead-frames", type=int, default=1, help="텍스트 선행 프레임 수")

    parser.add_argument("--target-window-sec", type=float, default=35.0, help="에피소드 목표 윈도우 길이(초)")
    parser.add_argument("--max-gap-sec", type=float, default=8.0, help="윈도우 분리 기준 최대 휴지기(초)")
    parser.add_argument("--inter-utt-pause-sec", type=float, default=0.5, help="71379 발화 간 기본 휴지기(초)")
    parser.add_argument("--max-overlap-sec", type=float, default=4.0, help="71379 최대 발화 중첩 허용치(초)")

    parser.add_argument("--max-samples-71693", type=int, default=None, help="71693 train 최대 생성 샘플 수")
    parser.add_argument("--max-lectures-71693", type=int, default=None, help="71693 분할당 최대 로드 강의 수")
    parser.add_argument("--max-samples-71379", type=int, default=None, help="71379 train 최대 생성 샘플 수")
    parser.add_argument("--max-val-samples", type=int, default=None, help="val 분할 데이터셋당 최대 생성 샘플 수")
    parser.add_argument("--io-threads", type=int, default=16, help="JSON 병렬 파싱 스레드 수")
    parser.add_argument("--overwrite", action="store_true", help="기존 .pt 덮어쓰기 (기본값은 이어하기 활성)")
    parser.add_argument("--no-verify", action="store_true", help="완료 후 데이터셋 로더 검증 생략")
    parser.add_argument("--no-auto-install", action="store_true", help="선택 패키지 자동 설치 비활성화")
    return parser


def build_train_parser() -> argparse.ArgumentParser:
    """Stage 1 문장 단위 지도학습(SFT) 실행용 ArgumentParser를 구성해 반환합니다."""
    parser = argparse.ArgumentParser(description="EDarch Stage 1 지도학습(SFT) 스크립트 (Whisper + Qwen2.5 + Mimi)")
    add_env_cli_args(parser, include_seed=False)

    parser.add_argument(
        "--llm-backbone",
        "--llm_backbone",
        dest="llm_backbone",
        type=str,
        default=DEFAULT_PRETRAINED_LLM,
        help=f"풀 사전학습 영·한 HuggingFace LLM 백본 ID 또는 로컬 경로 (기본값: {DEFAULT_PRETRAINED_LLM})",
    )
    parser.add_argument(
        "--src-audio-encoder",
        "--src_audio_encoder",
        dest="src_audio_encoder",
        type=str,
        default=DEFAULT_SRC_AUDIO_ENCODER,
        help=f"풀 사전학습 Block-Causal Whisper 인코더 ID 또는 경로 (기본값: {DEFAULT_SRC_AUDIO_ENCODER})",
    )
    parser.add_argument(
        "--init-mimi-codebooks",
        "--init_mimi_codebooks",
        dest="init_mimi_codebooks",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"타깃 한국어 audio_embs 초기화용 사전학습 Mimi 모델 ID (필수, 기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument(
        "--num-codebooks",
        type=int,
        choices=(8, 16),
        default=8,
        help="타깃 한국어 Mimi 코드북 수 Q (기본값: 8)",
    )
    parser.add_argument(
        "--src-audio-chunk-frames",
        type=int,
        default=4,
        help="Block-Causal Whisper 청크 크기(12.5Hz 프레임 수, 기본값: 4 = 320ms, 1 = 80ms)",
    )
    parser.add_argument(
        "--freeze-llm-epochs",
        type=int,
        default=1,
        help="Stage 1a 어댑터/Depformer 워밍업 동안 LLM·Whisper를 동결할 에폭 수 (기본값: 1)",
    )
    parser.add_argument(
        "--llm-lr-scale",
        type=float,
        default=0.15,
        help="사전학습 LLM 백본 차등 학습률 배율 (기본값: 0.15)",
    )
    parser.add_argument(
        "--unfreeze-audio-encoder-layers",
        type=int,
        default=2,
        help="Stage 1b 전체 SFT 시 미세조정할 Whisper 상위 층 개수 (0이면 완전 동결, 기본값: 2)",
    )
    parser.add_argument(
        "--audio-encoder-lr-scale",
        type=float,
        default=0.05,
        help="Whisper 인코더 미세조정 층 차등 학습률 배율 (기본값: 0.05)",
    )
    parser.add_argument("--init-from", type=Path, default=None, help="기존 EDarch 체크포인트에서 가중치 초기화")
    parser.add_argument("--resume", type=Path, default=None, help="중단된 체크포인트에서 학습 재개")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Gradient Checkpointing 활성화")

    parser.add_argument("--data-dir", type=Path, required=True, help="전처리된 학습 .pt 폴더 경로")
    parser.add_argument("--val-data-dir", type=Path, default=None, help="전처리된 검증(val) .pt 폴더 경로")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="에폭당 비복원 우선 추출로 학습에 사용할 파일 수 (기본값: 5000, 0이면 전체 사용)",
    )
    parser.add_argument("--crop-frames", type=int, default=None, help="최대 시퀀스 프레임 수")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 워커 수")
    parser.add_argument("--epochs", type=int, default=5, help="총 학습 에폭 수")
    parser.add_argument("--batch-size", type=int, default=2, help="배치 크기")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation 스텝 수")
    parser.add_argument("--lr", type=float, default=2e-4, help="어댑터/Depformer 최대 학습률")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument(
        "--optim",
        choices=("adamw", "adamw8bit", "paged_adamw8bit"),
        default="adamw",
        help="옵티마이저 선택: adamw, adamw8bit, paged_adamw8bit",
    )
    parser.add_argument(
        "--use-8bit-adam",
        "--8bit-adam",
        dest="use_8bit_adam",
        action="store_true",
        help="VRAM 절약용 bitsandbytes PagedAdamW8bit 간편 활성화 플래그",
    )
    parser.add_argument(
        "--bf16-weights",
        action="store_true",
        help="BF16 지원 GPU에서 가중치·그래디언트를 BF16으로 유지해 VRAM 50%% 추가 절감",
    )
    parser.add_argument("--warmup-steps", type=int, default=None, help="LR 워밍업 옵티마이저 스텝 수")
    parser.add_argument("--lr-patience", type=int, default=2500, help="손실 EMA 미개선 시 LR 감쇠 인내 스텝")
    parser.add_argument("--lr-epoch-patience", type=int, default=1, help="에폭 검증 손실 미개선 시 LR 감쇠 인내 에폭")
    parser.add_argument("--lr-factor", type=float, default=0.5, help="정체 감지 시 학습률 감쇠 배율")
    parser.add_argument("--lr-min-ratio", type=float, default=0.02, help="최소 학습률 하한 비율")
    parser.add_argument("--lr-threshold", type=float, default=1e-3, help="손실 개선 최소 상대 변화율")
    parser.add_argument("--lr-cooldown", type=int, default=500, help="학습률 감쇠 후 유예 스텝 수")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--cfg-dropout", type=float, default=0.1, help="CFG 조건 드롭아웃 확률")
    parser.add_argument("--pad-text-weight", type=float, default=0.10, help="PAD 침묵 토큰 동적 가중치 비율")
    parser.add_argument(
        "--sp-model",
        "--tokenizer",
        dest="sp_model",
        type=Path,
        default=None,
        help="번역 프리뷰용 토크나이저 경로 (미지정 시 edarch_tokenizer.json 또는 --llm-backbone 자동 사용)",
    )
    parser.add_argument("--preview-samples", type=int, default=2, help="에폭 종료마다 프리뷰 출력할 샘플 수")
    parser.add_argument("--no-amp", action="store_true", help="CUDA 혼합 정밀도 비활성화")
    parser.add_argument("--save-every", type=int, default=200, help="에폭 도중 중간 체크포인트 자동 저장 주기")
    parser.add_argument("--save-path", type=Path, default=get_default_checkpoint_path(), help="체크포인트 저장 경로")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    return parser


def build_grpo_parser() -> argparse.ArgumentParser:
    """Stage 2 GRPO 동시통역 강화학습 실행용 ArgumentParser를 구성해 반환합니다."""
    parser = argparse.ArgumentParser(
        description="EDarch Stage 2 GRPO(Group Relative Policy Optimization) 동시통역 강화학습 스크립트"
    )
    add_env_cli_args(parser, include_seed=False)

    parser.add_argument("--init-from", type=Path, default=get_default_checkpoint_path(), help="Stage 1 체크포인트 경로")
    parser.add_argument("--resume", type=Path, default=None, help="중단된 Stage 2 체크포인트에서 재개")
    parser.add_argument("--save-path", type=Path, default=get_default_grpo_checkpoint_path(), help="저장 경로")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Gradient Checkpointing 활성화")

    parser.add_argument("--data-dir", type=Path, required=True, help="전처리된 학습 .pt 폴더 경로")
    parser.add_argument("--val-data-dir", type=Path, default=None, help="전처리된 검증(val) .pt 폴더 경로")
    parser.add_argument("--max-val-prompts", type=int, default=32, help="에폭당 검증에 사용할 최대 프롬프트 수")
    parser.add_argument("--crop-src-frames", type=int, default=450, help="프롬프트 최대 소스 프레임 수")
    parser.add_argument("--max-tail-sec", type=float, default=6.0, help="롤아웃 무음 꼬리 최대 길이(초)")
    parser.add_argument(
        "--sp-model",
        "--tokenizer",
        dest="sp_model",
        type=Path,
        default=None,
        help="문자열 BLEU 평가용 토크나이저 경로 (미지정 시 edarch_tokenizer.json 또는 체크포인트 LLM 자동 사용)",
    )
    parser.add_argument("--hooks-module", type=str, default=None, help="custom_reward_fn 제공 모듈명")

    parser.add_argument(
        "--group-size",
        "--batch-size",
        dest="group_size",
        type=int,
        default=4,
        help="프롬프트당 롤아웃 그룹(배치) 크기 G",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="데이터 로더 워커 수 (호환용)")
    parser.add_argument("--ppo-epochs", type=int, default=1, help="그룹당 내부 정책 업데이트 횟수")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="중요도 비율 클리핑 범위")
    parser.add_argument("--kl-coef", type=float, default=0.02, help="기준 모델 대비 KL 페널티 계수")
    parser.add_argument("--ref-device", choices=("cpu", "cuda"), default="cpu", help="기준 모델 디바이스")
    parser.add_argument("--audio-pg-weight", type=float, default=0.15, help="타깃 오디오 정책 경사 가중치")
    parser.add_argument("--rollout-cfg-coef", type=float, default=1.0, help="롤아웃 CFG 계수")
    parser.add_argument("--temp-text", type=float, default=0.7, help="롤아웃 텍스트 샘플링 온도")
    parser.add_argument("--temp-audio", type=float, default=0.8, help="롤아웃 오디오 샘플링 온도")
    parser.add_argument("--top-k-text", type=int, default=50, help="롤아웃 텍스트 Top-k")
    parser.add_argument("--top-k-audio", type=int, default=250, help="롤아웃 오디오 Top-k")

    parser.add_argument("--reward-bleu-weight", type=float, default=1.0, help="BLEU 보상 가중치")
    parser.add_argument("--reward-latency-weight", type=float, default=0.15, help="초당 LAAL 지연 페널티 가중치")
    parser.add_argument("--reward-audio-weight", type=float, default=0.10, help="오디오 건강도 보상 가중치")
    parser.add_argument("--min-wait-frames", type=int, default=3, help="최소 청취 프레임 수")

    parser.add_argument("--epochs", type=int, default=1, help="GRPO 학습 에폭 수")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation 프롬프트 수")
    parser.add_argument("--lr", type=float, default=1e-5, help="학습률")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument(
        "--optim",
        choices=("adamw", "adamw8bit", "paged_adamw8bit"),
        default="adamw",
        help="옵티마이저 선택",
    )
    parser.add_argument(
        "--use-8bit-adam",
        "--8bit-adam",
        dest="use_8bit_adam",
        action="store_true",
        help="VRAM 절약용 bitsandbytes PagedAdamW8bit 간편 활성화 플래그",
    )
    parser.add_argument(
        "--bf16-weights",
        action="store_true",
        help="BF16 지원 GPU에서 정책 모델 가중치·그래디언트를 BF16으로 유지",
    )
    parser.add_argument("--warmup-steps", type=int, default=None, help="워밍업 스텝 수")
    parser.add_argument("--lr-patience", type=int, default=1000, help="보상 EMA 미개선 시 LR 감쇠 인내 스텝")
    parser.add_argument("--lr-epoch-patience", type=int, default=1, help="에폭 보상 미개선 시 LR 감쇠 인내 에폭")
    parser.add_argument("--lr-factor", type=float, default=0.5, help="정체 감지 시 학습률 감쇠 배율")
    parser.add_argument("--lr-min-ratio", type=float, default=0.02, help="최소 학습률 하한 비율")
    parser.add_argument("--lr-threshold", type=float, default=1e-3, help="보상 개선 최소 상대 변화율")
    parser.add_argument("--lr-cooldown", type=int, default=200, help="학습률 감쇠 후 유예 스텝 수")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--save-every", type=int, default=50, help="에폭 도중 중간 체크포인트 자동 저장 주기")
    parser.add_argument("--no-amp", action="store_true", help="CUDA 혼합 정밀도 비활성화")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    return parser


def build_infer_parser() -> argparse.ArgumentParser:
    """실시간 스트리밍 음성·텍스트 추론 실행용 ArgumentParser를 구성해 반환합니다."""
    parser = argparse.ArgumentParser(description="EDarch 실시간 스트리밍 동시통역 추론 스크립트")
    add_env_cli_args(parser, include_seed=False)

    parser.add_argument("--checkpoint", type=Path, default=get_default_checkpoint_path(), help="체크포인트 경로")
    parser.add_argument(
        "--mimi-model",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"타깃 한국어 음성 디코딩용 사전학습 Mimi 코덱 ID 또는 경로 (기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument(
        "--sp-model",
        "--tokenizer",
        dest="sp_model",
        type=Path,
        default=None,
        help="한국어 텍스트 디코딩용 토크나이저 경로 (미지정 시 체크포인트 LLM 토크나이저 자동 로드)",
    )
    parser.add_argument("--input-wav", type=Path, required=True, help="입력 영어 음성 WAV 경로")
    parser.add_argument(
        "--output-wav",
        type=Path,
        default=PROJECT_DIR / "outputs" / "EDarch_out.wav",
        help="번역된 한국어 음성 WAV 저장 경로",
    )
    parser.add_argument("--max-tail-sec", type=float, default=10.0, help="원문 종료 후 무음 꼬리 최대 길이(초)")
    parser.add_argument(
        "--eos-tail-frames",
        type=int,
        default=2,
        help="TEXT_EOS 감지 후 한국어 말미 음절 보호를 위해 추가 플러시할 오디오 프레임 수 (기본값: 2)",
    )
    parser.add_argument(
        "--cfg-coef",
        type=float,
        default=None,
        help="Classifier-Free Guidance 계수 (미지정 시 Stage 2는 1.0, Stage 1은 3.0 자동 선택)",
    )
    parser.add_argument(
        "--sim-bin",
        type=int,
        default=None,
        help="화자 유사도 조건 구간 ID (미지정 시 체크포인트의 default_sim_bin 자동 선택)",
    )
    parser.add_argument("--temp-audio", type=float, default=0.8, help="오디오 샘플링 온도")
    parser.add_argument("--temp-text", type=float, default=0.4, help="텍스트 샘플링 온도")
    parser.add_argument("--top-k-audio", type=int, default=250, help="오디오 Top-k")
    parser.add_argument("--top-k-text", type=int, default=50, help="텍스트 Top-k")
    parser.add_argument("--no-amp", action="store_true", help="CUDA 혼합 정밀도 비활성화")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    return parser


def build_verify_parser() -> argparse.ArgumentParser:
    """EDarch 풀 사전학습 하이브리드 아키텍처·이식 무결성 검증용 ArgumentParser를 반환합니다."""
    parser = argparse.ArgumentParser(
        description="EDarch 코어 신경망 및 풀 사전학습 하이브리드(LLM+Whisper+Mimi) 이식 무결성 검증 도구"
    )
    add_env_cli_args(parser, include_seed=True)
    parser.add_argument(
        "--verify-pretrained",
        action="store_true",
        help="실제 HuggingFace 풀 사전학습 하이브리드(LLM + Whisper + Mimi) 가중치 로드 및 이식까지 검증",
    )
    parser.add_argument(
        "--llm-backbone",
        "--llm_backbone",
        dest="llm_backbone",
        type=str,
        default=DEFAULT_PRETRAINED_LLM,
        help=f"풀 사전학습 검증용 LLM 모델 ID (기본값: {DEFAULT_PRETRAINED_LLM})",
    )
    parser.add_argument(
        "--src-audio-encoder",
        "--src_audio_encoder",
        dest="src_audio_encoder",
        type=str,
        default=DEFAULT_SRC_AUDIO_ENCODER,
        help=f"풀 사전학습 검증용 Whisper 인코더 ID (기본값: {DEFAULT_SRC_AUDIO_ENCODER})",
    )
    parser.add_argument(
        "--init-mimi-codebooks",
        "--init_mimi_codebooks",
        dest="init_mimi_codebooks",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"풀 사전학습 검증용 Mimi 모델 ID (기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument("--num-codebooks", type=int, choices=(8, 16), default=8, help="타깃 코드북 수 Q")
    return parser


def build_reencode_parser() -> argparse.ArgumentParser:
    """기존 `.pt` 파일을 새 LLM 토크나이저 및 Whisper `src_mel` 포맷(`[1+Q, T] + src_mel`)으로 마이그레이션하는 파서를 반환합니다."""
    parser = argparse.ArgumentParser(
        description="기존 전처리 .pt 데이터셋을 Qwen2.5 토크나이저 + Whisper FP16 src_mel 규격으로 고속 변환하는 도구"
    )
    add_env_cli_args(parser, include_seed=False)
    parser.add_argument(
        "--src-dir",
        type=Path,
        required=True,
        help="기존 전처리된 .pt 데이터셋 루트 디렉터리",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="변환된 .pt와 edarch_tokenizer.json을 저장할 디렉터리 (미지정 시 --src-dir 덮어쓰기)",
    )
    parser.add_argument(
        "--old-tokenizer",
        type=Path,
        default=None,
        help="기존 .pt 생성에 사용된 레거시 SentencePiece(.model) 경로. 생략 시 텍스트 변환을 건너뛰고 --add-whisper-mel만 수행",
    )
    parser.add_argument(
        "--hf-tokenizer",
        type=str,
        default=DEFAULT_PRETRAINED_LLM,
        help=f"새로 적용할 HuggingFace LLM 토크나이저 ID 또는 로컬 경로 (기본값: {DEFAULT_PRETRAINED_LLM})",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="모델 config.vocab_size 강제 지정 (미지정 시 HuggingFace AutoConfig에서 자동 조회)",
    )
    parser.add_argument(
        "--add-whisper-mel",
        action="store_true",
        help="기존 .pt의 영어 Mimi 코드를 kyutai/mimi로 복원해 Whisper FP16 src_mel을 추가하고 codes를 [1+Q, T]로 경량화",
    )
    parser.add_argument(
        "--src-audio-encoder",
        type=str,
        default=None,
        help=f"Whisper Mel 채널 수를 자동 조회할 모델 ID (예: {DEFAULT_SRC_AUDIO_ENCODER}). 지정 시 --add-whisper-mel 자동 활성",
    )
    parser.add_argument(
        "--whisper-num-mels",
        type=int,
        default=None,
        help="Whisper Log-Mel 채널 수 직접 지정 (기본값: 80, large-v3-turbo: 128)",
    )
    parser.add_argument(
        "--mimi-model",
        type=str,
        default=DEFAULT_MIMI_MODEL,
        help=f"--add-whisper-mel 사용 시 영어 파형 복원에 쓸 사전학습 Mimi 코덱 ID (기본값: {DEFAULT_MIMI_MODEL})",
    )
    parser.add_argument("--num-workers", type=int, default=8, help="병렬 변환 워커 스레드 수 (기본값: 8)")
    parser.add_argument("--max-files", type=int, default=None, help="테스트용 최대 변환 파일 수 제한")
    parser.add_argument("--overwrite", action="store_true", help="출력 경로에 이미 파일이 있어도 덮어쓰기")
    return parser
