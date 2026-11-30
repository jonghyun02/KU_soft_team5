# 영-한 실시간 스트리밍 동시통역 시스템

듀얼 스트림 계층형 트랜스포머(Temporal Transformer + Depformer) 기반의 영→한 실시간 음성-음성/텍스트 동시통역 아키텍처인 **EDarch**를 모듈형 파이썬 라이브러리(`libs/`)와 경량 실행 스크립트 구조로 구현한 코드베이스입니다.

**Hibiki-Zero** 패러다임을 적용하여 단어 단위 영-한 수동 정렬 데이터 없이도 다음 전체 파이프라인을 수행합니다:
1. **한국어 SentencePiece 토크나이저 구축 & Inner Monologue 정밀 정렬 전처리** (`verify.py` + `preprocess_datasets.py`)
2. **Stage 1: 동적 PAD 밸런싱 & 5,000개 비복원 샘플링 문장 단위 지도학습 (SFT)** (`train_16gb.py` / `sampling_train.py` / `train.py`)
3. **Stage 2: 반복 도배 억제형 GRPO(Group Relative Policy Optimization) 저지연 동시통역 강화학습** (`train_16gb.py` / `sampling_train.py` / `train_grpo.py`)
4. **80ms(12.5Hz) 프레임 단위 실시간 스트리밍 추론** (`run.py`)

---

## 1. 프로젝트 디렉터리 및 모듈 구조 (총 24개 파이썬 모듈)

```text
jang2/
├── preprocess_datasets.py          # [실행 전용] AI-Hub 71693 & 71379 Training/Validation 분할 일괄 전처리 진입점
├── train_16gb.py                   # [실행 전용] 16GB VRAM 하드웨어 맞춤형 자동 환경 구축 및 Stage 1 + Stage 2 통합 학습기
├── sampling_train.py               # [실행 전용] T4(15GB)~96GB 범용 5000개 비복원 샘플링 Stage 1 + Stage 2 통합 학습기
├── train.py                        # [실행 전용] Stage 1 문장 단위 지도학습(SFT) 단독 진입점
├── train_grpo.py                   # [실행 전용] Stage 2 GRPO 동시통역 강화학습 단독 진입점
├── run.py                          # [실행 전용] 실시간 스트리밍 음성·텍스트 추론 진입점
├── verify.py                       # [실행 전용] 토크나이저·코어 모델 자체 검증 및 단독 토크나이저 학습 진입점
├── requirements.txt                # 필수 의존성: PyTorch(>=2.7.0, CUDA 12.8 권장), torchaudio(<2.9.0), soundfile, sentencepiece
└── libs/                           # [코어 라이브러리 패키지] 모든 클래스·함수·통합 유틸리티 보관
    ├── __init__.py                 # PEP 562 지연 로드(Lazy Export) 기반 패키지 공개 API
    ├── env.py                      # 가상환경 부트스트랩, 디바이스 설정, 원자적 저장(atomic_torch_save), 공통 CLI 인자
    ├── cli.py                      # 가상환경 재실행 전 동작하는 순수 표준 라이브러리 기반 CLI ArgumentParser 빌더
    ├── config.py                   # EDarchConfig (1B/2B 프리셋, 스트림 수, 음향 딜레이 규격)
    ├── tokenizer.py                # 한국어 SentencePiece(.model) 토크나이저 학습·로더 및 공통 텍스트/JSON 정규화기
    ├── layers.py                   # RMSNormFP32, RoPE, SwiGLU, StepIndexed 모듈, KV 캐시, 딜레이 연산, 화자 조건화
    ├── codec.py                    # 통합 WAV 로더/리샘플러, CausalConv, Split RVQ, MiniMimiCodec, ExternalMimiCodec
    ├── model.py                    # EDarchModel (Temporal + Depformer, 동적 PAD 밸런싱 SFT 손실, GRPO 로그확률), 어휘 어댑테이션
    ├── optim.py                    # AMP, BF16 마스터 가중치, OS 맞춤형 8-bit/32-bit AdamW, 코사인+정체 감쇠 스케줄러
    ├── alignment.py                # Inner Monologue 정밀 정렬(Energy VAD / Whisper / 벡터화 CTC Viterbi) 및 WavLM 화자 유사도
    ├── preprocessing_common.py     # [공통 전처리 코어] 발화 구조체, 슬라이서, MMS/Edge TTS, 오버랩 Mimi 인코딩, 타임라인 조립기
    ├── dataset_parsing.py          # AI-Hub 71693·71379 Training/Validation 디렉터리 탐색 및 저메모리 병렬 JSON 파서
    ├── dataset_builder.py          # Training/Validation 저메모리 배치 분할 .pt 변환 및 전처리 빌더 (run_preprocess_datasets)
    ├── training.py                 # 5000개 비복원 샘플러, 5개 제한 LRU/체크포인트 캐시, T4 배치 증강, 실시간 번역 프리뷰, Stage 1 루프
    ├── grpo_rollout.py             # GRPOPromptDataset, 배치 병렬 스트리밍 롤아웃, 반복 억제 페널티 + Smoothed BLEU·LAAL 보상 평가기
    ├── grpo.py                     # GRPO Clipped Surrogate 정책 손실 + Schulman k3 KL 및 Stage 2 강화학습 루프(run_grpo_training)
    └── streaming.py                # EDarchStreamingGenerator, 실시간 스트리밍 추론(run_streaming_inference), 모델 무결성 검증
```

### 1.1 루트 실행 스크립트 (Execution Entrypoints)

| 실행 파일 | 위임 대상 라이브러리 / 함수 | 핵심 역할 |
| :--- | :--- | :--- |
| [`preprocess_datasets.py`](./preprocess_datasets.py) | `libs.dataset_builder.run_preprocess_datasets` | AI-Hub 71693·71379 `Training`/`Validation`(또는 단일 디렉터리) 구조를 탐색해 저메모리로 `train`/`val` 분할 `.pt` 일괄 구축 |
| [`train_16gb.py`](./train_16gb.py) | `sampling_train` + `libs.training` + `libs.grpo` | 16GB VRAM GPU 맞춤형 원클릭 학습기 (`bitsandbytes` 자동 설치, BF16 마스터 가중치, Windows `AdamW8bit` / Linux `PagedAdamW8bit`, 1.40B 경량 구성, 경로 자동 탐색 및 `--demo` 지원) |
| [`sampling_train.py`](./sampling_train.py) | `libs.training` + `libs.grpo` + `libs.grpo_rollout` | `--src_loc`, `--cp_loc`, `--save_loc` 인자로 T4(15GB)~96GB VRAM에 자동 적응하여 5,000개 비복원 샘플링 SFT + 수렴 게이트 기반 GRPO를 통합 수행 |
| [`train.py`](./train.py) | `libs.training.run_sft_training` | Stage 1 문장 단위 지도학습(SFT), 5,000개 비복원 샘플링, 실시간 번역 프리뷰 및 최소 손실 가중치 저장 |
| [`train_grpo.py`](./train_grpo.py) | `libs.grpo.run_grpo_training` | Stage 2 GRPO 그룹 롤아웃 저지연 강화학습, 반복 도배 억제 보상 및 `EDarch_grpo_ckpt.pt` 저장 |
| [`run.py`](./run.py) | `libs.streaming.run_streaming_inference` | 학습된 체크포인트 기반 실시간 영어→한국어 음성 합성 및 번역문 출력 (체크포인트 단계별 CFG·`sim_bin` 자동 정합) |
| [`verify.py`](./verify.py) | `libs.tokenizer.run_tokenizer_self_test`, `libs.streaming.run_bottom_up_verification` | 한국어 SentencePiece 토크나이저 검증/학습(`tokenizer`, `train-tokenizer`) 및 코어 모델 검증(`model`, `all`) |

### 1.2 중복 제거 및 통합된 공통 기능 요약 (`libs/`)

| 통합 유틸리티 | 위치 모듈 | 통합 효과 |
| :--- | :--- | :--- |
| `atomic_torch_save()`, `add_env_cli_args()` | [`libs/env.py`](./libs/env.py) | 전처리 `.pt` 및 체크포인트 저장 시 임시 파일 기록 후 지수 백오프 원자적 교체 일원화, 7개 실행 스크립트의 가상환경·디바이스 CLI 인자 등록 통합 |
| `resample_wav()`, `load_mono_wav_24k()`, `resolve_inference_codec()` | [`libs/codec.py`](./libs/codec.py) | 다채널 다운믹스·24kHz/16kHz 리샘플링 캐싱 및 내장 `MiniMimiCodec` / 외부 `ExternalMimiCodec`(`kyutai/mimi`) 선택 로직 일원화 |
| `assemble_multistream_example()`, `encode_mimi_timeline()`, `resolve_default_sim_bin()` | [`libs/preprocessing_common.py`](./libs/preprocessing_common.py) | 71693·71379 공통 발화 슬라이서, 한국어 MMS/Edge TTS, 오버랩 안전 Mimi 인코딩, 타임라인·메타데이터 정합 조립 및 이진 분할 이어하기 통합 |
| `apply_bf16_master_weights_if_supported()`, `resolve_optim_type()`, `build_optimizer()`, `WarmupCosinePlateauScheduler` | [`libs/optim.py`](./libs/optim.py) | Stage 1·Stage 2 공통 AMP, BF16 마스터 가중치, OS별 최적 8-bit AdamW(`AdamW8bit` / `PagedAdamW8bit`) 직렬화·복원, 코사인+정체 감쇠 스케줄러 통합 |
| `GRPOPromptDataset`, `rollout_group_trajectories()`, `evaluate_rollout_group_rewards()` | [`libs/grpo_rollout.py`](./libs/grpo_rollout.py) | `train_grpo.py`, `sampling_train.py`, `train_16gb.py`가 공유하는 병렬 스트리밍 롤아웃 및 반복 도배 억제형 BLEU·LAAL 보상 산출 모듈화 |

---

## 2. 모듈 간 상호 참조 관계 (Cross-Reference Architecture)

### 2.1 실행 진입점 ↔ `libs/` 패키지 계층 의존성 다이어그램

루트 실행 스크립트들은 가상환경 부트스트랩 전까지 순수 표준 라이브러리 모듈(`libs.cli`, `libs.env`)만 임포트하며, 가상환경 진입 이후 `libs/` 내 파이프라인·학습·추론 모듈을 지연 호출합니다.

```mermaid
flowchart TD
    subgraph RUNNERS["루트 실행 스크립트 계층 (CLI Runners)"]
        R_PREP["preprocess_datasets.py"]
        R_16GB["train_16gb.py (16GB 맞춤 통합)"]
        R_SAMP["sampling_train.py (T4~96GB 통합)"]
        R_TRAIN["train.py"]
        R_GRPO["train_grpo.py"]
        R_TRY["run.py"]
        R_VER["verify.py"]
    end

    subgraph BOOT["부트스트랩 & CLI 계층 (Pure Stdlib)"]
        CLI["libs/cli.py (ArgumentParser 빌더)"]
        ENV["libs/env.py (가상환경 / 디바이스 / atomic_torch_save)"]
    end

    subgraph PIPELINES["파이프라인·학습·추론 엔진 계층 (libs/)"]
        PIPE_PREP["libs/dataset_builder.py"]
        PREP_PARSE["libs/dataset_parsing.py (탐색 / 병렬 JSON 파서)"]
        PREP_COM["libs/preprocessing_common.py (슬라이서 / TTS / 조립기)"]
        ALIGN["libs/alignment.py (Energy / Whisper / CTC / WavLM)"]
        PIPE_SFT["libs/training.py (5000개 비복원 샘플러 / 5개 캐시 / T4 증강 / SFT)"]
        PIPE_GRPO["libs/grpo.py (Stage 2 GRPO 루프)"]
        GRPO_ROLL["libs/grpo_rollout.py (롤아웃 / 반복 억제 BLEU·LAAL 보상)"]
        PIPE_STREAM["libs/streaming.py (EDarchStreamingGenerator / 추론)"]
        OPTIM["libs/optim.py (AMP / BF16 / 8-bit AdamW / 코사인+정체 스케줄러)"]
    end

    subgraph CORE["코어 신경망·코덱·토크나이저 계층 (libs/)"]
        MODEL["libs/model.py (EDarchModel / 동적 PAD 밸런싱 / 어휘 어댑테이션)"]
        CODEC["libs/codec.py (MiniMimiCodec / ExternalMimiCodec / WAV 로더)"]
        LAYERS["libs/layers.py (RoPE / KV캐시 / StepIndexed / 딜레이)"]
        CFG["libs/config.py (EDarchConfig)"]
        TOK["libs/tokenizer.py (SentencePiece)"]
    end

    R_PREP & R_TRAIN & R_GRPO & R_TRY & R_VER --> CLI & ENV
    R_SAMP --> ENV
    R_16GB --> ENV & R_SAMP & CLI
    R_PREP --> PIPE_PREP
    R_TRAIN --> PIPE_SFT
    R_GRPO --> PIPE_GRPO
    R_SAMP & R_16GB --> PIPE_SFT & PIPE_GRPO & GRPO_ROLL
    R_TRY --> PIPE_STREAM
    R_VER --> TOK & PIPE_STREAM

    PIPE_PREP --> PREP_PARSE & PREP_COM & ALIGN & CODEC & TOK & CFG & ENV
    PREP_PARSE --> PREP_COM & TOK
    PREP_COM --> CODEC & TOK & ENV
    ALIGN --> CODEC
    PIPE_SFT --> MODEL & CODEC & OPTIM & CFG & ENV
    PIPE_GRPO --> GRPO_ROLL & MODEL & CODEC & OPTIM & TOK & CFG & ENV
    GRPO_ROLL --> MODEL & PIPE_STREAM & PIPE_SFT & CFG
    PIPE_STREAM --> MODEL & CODEC & OPTIM & TOK & CFG & ENV

    MODEL --> LAYERS & CFG
    CODEC --> CFG
```

### 2.2 파이썬 코드에서 `libs` 패키지 직접 임포트 예시

루트 스크립트 실행 외에도 외부 파이썬 코드에서 `libs`를 일반 라이브러리처럼 바로 임포트해 사용할 수 있습니다(`libs/__init__.py`의 지연 로딩 적용으로 토크나이저 유틸리티나 `EDarchConfig` 단독 임포트 시에는 PyTorch가 로드되지 않습니다):

```python
from libs import (
    EDarchConfig,
    EDarchModel,
    EDarchStreamingGenerator,
    MiniMimiCodec,
    adapt_EDarch_for_korean_vocab,
    load_korean_tokenizer,
    run_preprocess_datasets,
    train_korean_sentencepiece,
)
```

---

## 3. 전체 파이프라인 및 아티팩트 흐름도 (End-to-End Workflow)

```mermaid
flowchart LR
    subgraph S1["1단계: 토크나이저 구축 & 정밀 전처리 (preprocess_datasets.py)"]
        RAW["AI-Hub 71693 / 71379 (Training/Validation JSON + EN/KO WAV)"]
        TOK_SPM["SentencePiece 모델 (ko_spm.model)"]
        ALIGN_ENG["정밀 정렬 엔진 (libs/alignment.py)"]
        PT_OUT["전처리 샘플 (train/*.pt, val/*.pt) codes: [1+2Q, T], sim_bin, src_end_frames, ref_token_groups"]

        RAW -->|"미존재 시 자동 학습"| TOK_SPM
        RAW --> ALIGN_ENG
        TOK_SPM --> ALIGN_ENG --> PT_OUT
    end

    subgraph S2A["2-1단계: Stage 1 문장 SFT (train_16gb.py / sampling_train.py / train.py)"]
        SFT_LOOP["EDarchModel.compute_loss (동적 PAD 밸런싱 + 5000개 비복원 샘플링)"]
        CKPT1["Stage 1 최적 가중치 (EDarch_ckpt.pt / *_sft_best.pt)"]

        PT_OUT --> SFT_LOOP --> CKPT1
    end

    subgraph S2B["2-2단계: Stage 2 GRPO 강화학습 (train_16gb.py / sampling_train.py / train_grpo.py)"]
        ROLLOUT["그룹 롤아웃 G개 스트리밍 생성 (EDarchStreamingGenerator)"]
        REWARD["보상 평가: BLEU(정확도) - 실시간 LAAL(지연) - 반복도배·조기추측 페널티"]
        GRPO_LOSS["GRPO Clipped PG + k3 KL (compute_token_log_probs)"]
        CKPT2["Stage 2 저지연 체크포인트 (EDarch_grpo_ckpt.pt / *_best.pt)"]

        PT_OUT --> ROLLOUT
        CKPT1 -->|"수렴 게이트 통과 시 진입"| ROLLOUT --> REWARD
        TOK_SPM -.->|"문자열 BLEU 평가"| REWARD
        REWARD --> GRPO_LOSS --> CKPT2
    end

    subgraph S3["3단계: 실시간 스트리밍 추론 (run.py)"]
        IN_WAV["입력 영어 음성 (--input-wav)"]
        STREAM["80ms 단위 저지연 동시통역 스트리밍"]
        OUT_WAV["번역 한국어 음성 (EDarch_out.wav) + 한국어 번역 텍스트"]

        IN_WAV --> STREAM
        CKPT2 --> STREAM
        TOK_SPM -->|"DecodeIds"| OUT_WAV
        STREAM --> OUT_WAV
    end
```

> [!IMPORTANT]
> **토크나이저(`ko_spm.model`) 운용 주의사항**
> - SentencePiece 토크나이저 생성은 GPU 딥러닝이 아니라 코퍼스의 서브워드 빈도를 집계해 단어장 번호(`0 ~ text_card-1`)를 매기는 **CPU 통계 작업(수 초~수십 초 소요)** 입니다.
> - `preprocess_datasets.py` 실행 시 `--tokenizer`로 지정한 파일(또는 `<output-dir>/ko_spm.model`)이 없으면 수집된 코퍼스로부터 자동으로 생성됩니다(또는 `python verify.py train-tokenizer --input ... --output ./ko_spm.model`로 사전 생성 가능).
> - **한 번 생성된 `ko_spm.model`은 토큰 번호 체계 고정을 위해 절대 덮어쓰지 말고 Stage 1·Stage 2 학습과 `run.py`까지 동일한 파일로 재사용**해야 합니다.

---

## 4. 코어 아키텍처 및 멀티스트림 규격 (`libs/config.py`, `libs/model.py`)

### 4.1 멀티스트림 텐서 규격 (`codes: [B, 1 + 2Q, T]`)
모든 학습 데이터(`.pt`)와 모델 입출력이 공유하는 시퀀스 구조입니다.
- **스트림 `0` (`1`개)**: 타깃 한국어 텍스트 토큰 (**Inner Monologue**). 대기 프레임은 `TEXT_PAD_ID(3)`, 번역 종료 프레임은 `TEXT_EOS_ID(2)`.
- **스트림 `1 .. Q` (`Q`개)**: 타깃(한국어) 음성의 Mimi RVQ 코드북 (`1`: Semantic 코드북, `2..Q`: Acoustic 잔차 코드북).
- **스트림 `Q+1 .. 2Q` (`Q`개)**: 소스(영어) 음성의 Mimi RVQ 코드북 (`Q+1`: Semantic 코드북, `Q+2..2Q`: Acoustic 잔차 코드북).
- **Acoustic Delay 패턴 (`cfg.delays`)**: 텍스트와 각 오디오 스트림의 첫 번째(Semantic) 코드북은 지연 `0`, 나머지 `Q-1`개 Acoustic 코드북은 `1` 프레임 지연을 가집니다 (`[0] + [0, 1, ..., 1] + [0, 1, ..., 1]`).

### 4.2 모델 프리셋 비교 (`EDarchConfig`)

| 프리셋 메서드 | `--preset` 인자 | `dim` / `layers` / `heads` | `depformer_dim` / `layers` | `audio_card` | `text_card` (기본) | 스트림당 코드북 ($Q$) | 총 스트림 ($1+2Q$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EDarch_m_1b()` | `1b` (기본값) | 2048 / 16 / 16 | 1024 / 4 | 2048 | 32000 | 8 | 17 |
| `EDarch_2b()` | `2b` | 2560 / 24 / 20 | 1024 / 4 | 2048 | 32000 | 16 | 33 |

---

## 5. `libs/` 하위 모듈 상세 설명

- **[`libs/env.py`](./libs/env.py)**: Windows OneDrive 동기화 잠금 방지를 위해 가상환경(`%LOCALAPPDATA%\EDarch_venv`)과 기본 체크포인트(`%LOCALAPPDATA%\EDarch_checkpoints\`)를 외부 경로에 구성하고, `ensure_venv_and_reexec()`, `setup_device()`, `atomic_torch_save()`, `add_env_cli_args()`를 제공합니다.
- **[`libs/cli.py`](./libs/cli.py)**: PyTorch 설치 이전 단계에서도 즉시 동작하도록 순수 표준 라이브러리만으로 구성된 표준 실행 스크립트(`preprocess_datasets`, `train`, `train_grpo`, `run`, `verify`) 전용 `ArgumentParser` 팩토리 모듈입니다.
- **[`libs/config.py`](./libs/config.py)**: `EDarchConfig` 데이터클래스를 정의하며 `1b`/`2b` 프리셋 생성 및 직렬화 복원(`from_dict`)을 담당합니다.
- **[`libs/tokenizer.py`](./libs/tokenizer.py)**: 한국어 NFC 정규화 및 UTF-8 Byte-Fallback을 지원하는 `sentencepiece` 모델 학습기(`train_korean_sentencepiece`), 로더(`load_korean_tokenizer`), 공통 JSON/타임스탬프 정규화기 및 AI-Hub 71693·71379 코퍼스 추출기를 제공합니다.
- **[`libs/layers.py`](./libs/layers.py)**: `RMSNormFP32`, 시간축 `RotaryEmbedding`, `StepIndexedLinear`/`StepIndexedSwiGLU`, `LayerKVCache`, `StreamingTransformerStack`, `SpeakerSimilarityConditioner`, `text-only` 마스킹 안전 시퀀스 딜레이 연산을 포함합니다.
- **[`libs/codec.py`](./libs/codec.py)**: 부분 Seek를 지원하는 통합 오디오 로더(`load_mono_wav_24k`), 인과 합성곱 기반 내장 RVQ 코덱(`MiniMimiCodec`), HuggingFace `kyutai/mimi` 래퍼(`ExternalMimiCodec`)를 제공합니다.
- **[`libs/model.py`](./libs/model.py)**: 계층형 트랜스포머 `EDarchModel`(동적 `PAD(3)` 빈도 정규화 및 `word_acc`·`speak_rate` 실시간 측정이 내장된 `compute_loss`, 롤아웃 샘플링 정합형 `compute_token_log_probs`, 추론 전용 가중치 로더 `load_state_dict_for_inference`)과 한국어 어휘 교체 함수 `adapt_EDarch_for_korean_vocab()`을 포함합니다.
- **[`libs/optim.py`](./libs/optim.py)**: AMP 자동 정밀도 결정(`resolve_amp_context`), 가중치·그래디언트 VRAM 50% 절감용 BF16 마스터 가중치 전환(`apply_bf16_master_weights_if_supported`), OS 드라이버별 최적 8-bit/32-bit `AdamW` 선택 및 빌더(`resolve_optim_type`, `build_optimizer` — Windows WDDM Unified Memory 지연 방지를 위한 `AdamW8bit` 자동 선택 포함), `weights_only=True` 호환 옵티마이저 직렬화·안전 복원(`sanitize_optimizer_state_for_save`, `load_optimizer_state_safely`), 선형 워밍업 + 코사인 어닐링 + 정체(Plateau) 감지 자동 학습률 감쇠 스케줄러(`WarmupCosinePlateauScheduler`), Grad Clipping 스텝 헬퍼를 제공합니다.
- **[`libs/alignment.py`](./libs/alignment.py)**: 12.5Hz 프레임 RMS 에너지/적응형 VAD 정렬(`align_tokens_by_acoustic_energy`), Whisper 단어 타임스탬프 정렬, 벡터화된 한국어 Wav2Vec2 CTC Viterbi 강제 정렬(`_viterbi_ctc_forced_align`), WavLM 화자 유사도 계산기를 제공합니다.
- **[`libs/preprocessing_common.py`](./libs/preprocessing_common.py)**: 발화 데이터클래스(`UtteranceSpan`, `BroadcastUtterance71379`), 고속 디렉터리 스캐너(`fast_scandir_files`), 한국어 연음 로마자 변환 및 MMS/Edge TTS 합성기, 인과 오버랩 Mimi 인코딩(`encode_mimi_timeline`), 멀티스트림 타임라인 조립기(`assemble_multistream_example`), 이진 분할 윈도우 트리 인덱서를 제공합니다.
- **[`libs/dataset_parsing.py`](./libs/dataset_parsing.py)**: AI-Hub 71693(국제학술대회) 및 71379(방송콘텐츠) `Training`/`Validation` 폴더 구조를 자동 탐색(`discover_71693_splits`, `discover_71379_splits`)하고 저메모리 멀티스레드로 JSON 라벨 및 Sublabel 한국어 코퍼스를 파싱(`parse_71693_split`, `parse_71379_split`)합니다.
- **[`libs/dataset_builder.py`](./libs/dataset_builder.py)**: 파싱된 발화 그룹을 초과 길이 자동 이진 분할(`_w0000_p0`/`_p1`)과 이어하기를 적용해 `.pt` 텐서로 변환(`process_71693_to_pt`, `process_71379_to_pt`)하고 데이터셋 로더 검증을 수행하는 통합 전처리 빌더(`run_preprocess_datasets`)입니다.
- **[`libs/training.py`](./libs/training.py)**: 최대 5개 제한 인메모리 `.pt` LRU 캐시(`BoundedPtCache`), 최대 5개 에폭 체크포인트 롤링 캐시(`enforce_checkpoint_cache_limit`), 에폭당 5,000개 비복원 우선 추출 및 잔여 부족분 랜덤 샘플러(`select_non_overlapping_epoch_files`), 코랩 T4(15GB) 호환 마이크로 배치 자동 스케일러(`resolve_t4_compatible_batch_plan`), OOM 자동 분할 누적(`forward_backward_with_oom_split`) 및 온더플라이 배치 데이터 어그멘테이션(`apply_batch_augmentation`), 에폭별 실시간 한국어 번역 콘솔 프리뷰(`run_live_translation_preview`), 기존 최소 손실 보존 가드(`read_existing_checkpoint_loss`), 에폭 및 배치 단위 중단 지점 즉시 재개를 포함한 Stage 1 지도학습 루프(`run_sft_training`)를 제공합니다.
- **[`libs/grpo_rollout.py`](./libs/grpo_rollout.py)**: Stage 2 프롬프트 데이터셋(`GRPOPromptDataset`), 배치 병렬 스트리밍 롤아웃(`rollout_group_trajectories`), 고빈도 단어 무한 도배 억제 페널티(`compute_repetition_penalty`)가 결합된 양방향 길이 제어 Smoothed BLEU 및 실시간 LAAL 지연시간 복합 보상 산출기(`evaluate_rollout_group_rewards`)를 제공합니다.
- **[`libs/grpo.py`](./libs/grpo.py)**: CPU 롤아웃 버퍼 오프로딩이 적용된 Clipped Surrogate Policy Gradient + Schulman k3 KL 손실(`compute_grpo_loss`), 검증 롤아웃 평가 및 실시간 한국어 번역 프리뷰가 포함된 Stage 2 GRPO 강화학습 루프(`run_grpo_training`)를 제공합니다.
- **[`libs/streaming.py`](./libs/streaming.py)**: 음향 딜레이 역정렬 링 버퍼를 내장한 `EDarchStreamingGenerator`, 체크포인트 단계별 CFG·`sim_bin` 자동 선택 및 말미 음절 보호 플러시(`--eos-tail-frames`)가 적용된 WAV 입출력 추론 파이프라인(`run_streaming_inference`), 모델 전 과정 무결성 검증(`run_bottom_up_verification`)을 제공합니다.

---

## 6. 실행 방법 (Quick Start)

모든 루트 실행 스크립트는 최초 실행 시 가상환경 구축을 자동 수행합니다(현재 파이썬 환경에서 즉시 실행하려면 `--no-venv` 추가).

### 6.1 토크나이저 및 코어 아키텍처 검증·단독 토크나이저 생성 (`verify.py`)
```powershell
python verify.py tokenizer

python verify.py train-tokenizer --input ./raw/json --output ./ko_spm.model --vocab-size 32000

python verify.py model --preset 1b
```

### 6.2 데이터셋 정밀 전처리 및 토크나이저 자동 생성 (`preprocess_datasets.py`)
```powershell
python preprocess_datasets.py --dir-71693 D:\data --dir-71379 D:\data2 --output-dir E:\preprocessed_edarch `
    --preset 1b --tokenizer ./ko_spm.model --codec mimi --mimi-model kyutai/mimi --align-mode energy

python preprocess_datasets.py --dir-71379 ./raw/71379 --only-71379 --output-dir ./data_pt `
    --preset 1b --tokenizer ./ko_spm.model --codec mimi --mimi-model kyutai/mimi `
    --align-mode ctc --ctc-align-model kresnik/wav2vec2-large-xlsr-korean
```

### 6.3 16GB VRAM 로컬/워크스테이션 원클릭 통합 학습 (`train_16gb.py`)
RTX 4060 Ti / 4070 Ti Super / 4080 / 5070 Ti 등 **16GB VRAM 환경**에 맞춰 가상환경·`bitsandbytes` 설치부터 Stage 1(SFT) + Stage 2(GRPO)까지 한 번에 수행합니다.
- **16GB 전용 메모리 최적화**: BF16 마스터 가중치, OS별 최적 8-bit AdamW(Windows WDDM에서는 Unified Memory 점유 지연을 막기 위해 `AdamW8bit`, Linux에서는 `PagedAdamW8bit` 자동 적용), Gradient Checkpointing, 소스 오디오 보조 손실 비활성화(`1.77B → 1.40B`, 약 2.5GB 절감), CUDA 메모리 단편화 방지 할당자(`max_split_size_mb:128`) 및 Windows 콘솔 마우스 클릭 멈춤(QuickEdit) 자동 해제를 기본 적용합니다.
- **자동 경로 탐색 및 즉시 재개**: `--src-loc` 미지정 시 `E:/preprocessed_edarch`, `D:/preprocessed_edarch`, `./preprocessed_edarch`, `./data_pt` 순으로 데이터셋을 자동 탐색하며, 중단 후 재실행 시 진행된 배치 지점부터 이어서 학습합니다.

```powershell
# 실제 데이터셋 없이 16GB VRAM 파이프라인 즉시 스모크 테스트 (합성 데이터)
python train_16gb.py --demo

# 전처리 데이터셋 자동 탐색(또는 --src-loc 지정) 후 Stage 1 SFT + 수렴 게이트 기반 Stage 2 GRPO 통합 실행
python train_16gb.py --src-loc E:\preprocessed_edarch --tokenizer E:\preprocessed_edarch\ko_spm.model

# Stage 1 SFT만 단독 실행하거나, 기존 Stage 1 가중치로 Stage 2 GRPO만 단독 실행
python train_16gb.py --src-loc E:\preprocessed_edarch --stage sft
python train_16gb.py --src-loc E:\preprocessed_edarch --stage grpo
```

### 6.4 T4(15GB)~96GB 범용 5,000개 비복원 샘플링 통합 학습 (`sampling_train.py`)
코랩 T4(15GB)부터 A100/H100(80~96GB)까지 GPU VRAM 용량을 자동 감지해 마이크로 배치·누적 스텝·배치 어그멘테이션을 최적화하며, 에폭당 5,000개 파일을 비복원 우선 추출(마지막 부족 구간만 랜덤 샘플링)하여 학습합니다.
- **최대 5개 캐싱 제한**: 인메모리 `.pt` 텐서 LRU 캐시와 `--cp_loc` 내 에폭별 체크포인트 파일을 모두 최대 5개까지만 유지합니다.
- **기존 최소 Loss 보존**: `--save_loc`에 이미 저장된 가중치의 Loss가 현재 에폭 Loss보다 작으면 기존 가중치를 덮어쓰지 않고 유지합니다.
- **중단 지점 즉시 재개**: 학습 도중 중단되어도 동일 명령어로 다시 실행하면 완료된 에폭 및 현재 에폭 내 진행된 배치까지 건너뛰고 즉시 이어서 학습합니다.
- **실시간 한국어 번역 프리뷰**: 매 에폭 종료 시 실제 검증 샘플의 영어 음성을 스트리밍 추론해 디코딩된 한국어 번역 결과를 콘솔에 출력합니다.

```bash
python sampling_train.py --no-venv \
    --src_loc "/content/drive/MyDrive/preprocessed_edarch" \
    --cp_loc "/content/drive/MyDrive/edarch_checkpoints/epochs" \
    --save_loc "/content/drive/MyDrive/edarch_checkpoints/EDarch_ckpt.pt"
```

### 6.5 Stage 1 단독 문장 단위 지도학습 (`train.py`)
```powershell
python train.py --preset 1b --grad-checkpointing --batch-size 1 --epochs 2 --steps-per-epoch 5

python train.py --preset 1b --ko-vocab-size 32000 --data-dir E:\preprocessed_edarch\train `
    --val-data-dir E:\preprocessed_edarch\val --sample-size 5000 --pad-text-weight 0.10 `
    --use-8bit-adam --bf16-weights --grad-checkpointing --batch-size 2 --grad-accum-steps 16 --epochs 10
```

### 6.6 Stage 2 단독 GRPO 저지연 동시통역 강화학습 (`train_grpo.py`)
```powershell
python train_grpo.py --preset 1b --grad-checkpointing --group-size 4 --steps-per-epoch 3

python train_grpo.py --init-from ./EDarch_ckpt.pt --data-dir E:\preprocessed_edarch\train `
    --val-data-dir E:\preprocessed_edarch\val --tokenizer ./ko_spm.model `
    --use-8bit-adam --bf16-weights --grad-checkpointing --group-size 4 --kl-coef 0.04 `
    --reward-bleu-weight 1.0 --reward-latency-weight 0.15 `
    --lr 1e-5 --epochs 2 --save-path ./EDarch_grpo_ckpt.pt
```

### 6.7 실시간 스트리밍 추론 (`run.py`)
`--cfg-coef`와 `--sim-bin`을 생략하면 체크포인트 메타데이터(Stage 1은 `cfg_coef=3.0`, Stage 2 GRPO는 `rollout_cfg_coef=1.0`, 화자 유사도는 학습된 `default_sim_bin`)에 맞춰 자동으로 최적 조건이 선택됩니다.
```powershell
python run.py --checkpoint ./EDarch_ckpt_best.pt --mimi-model kyutai/mimi --tokenizer ./ko_spm.model `
    --input-wav ./sample_en.wav --output-wav ./outputs/EDarch_out.wav
```

### 6.8 실시간 스트리밍 추론 상세 흐름도 (`run_streaming_inference` & `EDarchStreamingGenerator`)

```mermaid
flowchart TD
    subgraph INIT["1. 초기화 및 입력 인코딩 (run_streaming_inference)"]
        IN_ARGS["입력 영어 WAV (--input-wav) + 체크포인트 (--checkpoint) + 토크나이저 (ko_spm.model)"]
        LOAD_MODEL["EDarchModel 추론 가중치 로드 (load_state_dict_for_inference) & 코덱 초기화 (resolve_inference_codec)"]
        LOAD_WAV["24kHz 모노 파형 변환 (load_mono_wav_24k) 및 무음 패딩 프레임 생성"]
        MIMI_ENC["Mimi 코덱 인코딩: 12.5Hz (80ms) 소스 RVQ 토큰 src_codes [1, Q, T] & silence_code [1, Q, 1]"]
        INIT_GEN["EDarchStreamingGenerator 초기화: ring_cache [B, 1+2Q, ring_len], temporal_kv 캐시, 단계별 자동 CFG·sim_bin 조건 임베딩 (cond_emb)"]

        IN_ARGS --> LOAD_MODEL --> LOAD_WAV --> MIMI_ENC --> INIT_GEN
    end

    subgraph LOOP["2. 80ms 프레임 단위 스트리밍 루프 (EDarchStreamingGenerator.step)"]
        FEED_SEL{"현재 프레임 구간 판별"}
        SRC_FEED["원문 구간 (t < T): src_codes[:, :, t:t+1] 입력 (suppress_eos=True)"]
        TAIL_FEED["무음 꼬리 구간 (t >= T): silence_code 입력 (suppress_eos=False)"]
        RING_WRITE["1) 딜레이 링 버퍼 기록 및 읽기: 소스 토큰을 (step_offset + 1 + delay) 위치에 기록 후 현재 스텝의 지연 정렬된 멀티스트림 입력 [B, 1+2Q, 1] 추출"]
        TEMP_FWD["2) Temporal Transformer 순전파: temporal_kv 슬라이딩 캐시 갱신 및 CFG 조건 결합 -> 시간 은닉 상태 z_t & 텍스트 로짓 산출"]
        SAMPLE_TXT["3) 한국어 텍스트 토큰 샘플링 (sample_top_k): 원문 진행 중 조기 EOS 억제 후 Inner Monologue 서브워드 토큰(또는 PAD/EOS) 결정"]
        DEP_LOOP["4) Depformer 깊이축 순차 생성 (cb = 0 .. Q-1): z_t와 직전 토큰(텍스트 -> 코드북 0 -> ... -> Q-2)을 입력받아 타깃 한국어 오디오 RVQ 코드북 Q개 샘플링"]
        RING_UNDELAY["5) 생성 토큰 링 버퍼 저장 및 음향 딜레이 역정렬: step_offset > max_delay 시점부터 시간축이 복원된 (aligned_text, aligned_audio) 방출"]
        EOS_CHECK{"종료 조건 검사"}

        FEED_SEL -->|"원문 프레임 진행 중"| SRC_FEED --> RING_WRITE
        FEED_SEL -->|"원문 종료 후 꼬리 플러시"| TAIL_FEED --> RING_WRITE
        RING_WRITE --> TEMP_FWD --> SAMPLE_TXT --> DEP_LOOP --> RING_UNDELAY --> EOS_CHECK
        EOS_CHECK -->|"미종료: 다음 80ms 프레임"| FEED_SEL
    end

    subgraph OUT["3. 디코딩 및 최종 출력 저장"]
        MIMI_DEC["Mimi 코덱 디코딩: 누적된 타깃 오디오 코드 [1, Q, T_out] -> 24kHz 한국어 음성 파형 복원 및 WAV 저장 (--output-wav)"]
        SPM_DEC["SentencePiece 디코딩: TEXT_PAD_ID(3) 및 TEXT_EOS_ID(2) 제외 후 DecodeIds로 한국어 번역문 출력"]
    end

    INIT_GEN --> FEED_SEL
    EOS_CHECK -->|"TEXT_EOS_ID(2) 감지 후 eos_tail_frames(2프레임) 추가 플러시 완료 또는 max_tail_sec 도달"| MIMI_DEC & SPM_DEC
```
