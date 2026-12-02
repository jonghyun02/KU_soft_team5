# 영-한 실시간 스트리밍 동시통역 시스템 (EDarch)

사전학습된 **Block-Causal Whisper 오디오 인코더(귀)** + **영·한 이중언어 LLM 백본(뇌)** + **Depformer & Mimi 코드북(입)**을 하나의 End-to-End 스트리밍 트랜스포머로 결합한 영→한 실시간 음성-음성/텍스트 동시통역 시스템입니다.

**기본 사전학습 스택 (별도 인자 없이 자동 적용)**:
- **귀 (영어 입력)**: `openai/whisper-small` (320ms = 4프레임 @ 12.5Hz Block-Causal KV 캐시 스트리밍 + `AudioFrameProjector`)
- **뇌 (번역 & Inner Monologue)**: `Qwen/Qwen2.5-1.5B` (GQA + NeoX RoPE + SwiGLU Temporal Transformer + 내장 영·한 토크나이저)
- **입 (한국어 음성 합성)**: 4층 Depth Transformer (`Depformer`) + `kyutai/mimi` 사전학습 RVQ 코드북 중심 초기화 및 24kHz 디코더

**Hibiki-Zero** 패러다임을 적용하여 단어 단위 영-한 수동 정렬 없이 다음 전체 파이프라인을 수행합니다:
1. **Whisper Log-Mel + Mimi 한국어 코드북 + Inner Monologue 정밀 전처리** (`preprocess_datasets.py` / 기존 `.pt` 고속 변환 `reencode_pt_tokenizer.py`)
2. **Stage 1: 2단계 SFT (Stage 1a 어댑터·Depformer 워밍업 → Stage 1b 3단 차등 LR 전체 SFT)** (`train.py` / `sampling_train.py`)
3. **Stage 2: 반복 도배 억제형 GRPO(Group Relative Policy Optimization) 저지연 동시통역 강화학습** (`train_grpo.py` / `sampling_train.py`)
4. **320ms 청크 / 80ms 출력 프레임 실시간 스트리밍 추론** (`run.py`)

---

## 1. 프로젝트 디렉터리 및 모듈 구조

```text
jang2/
├── preprocess_datasets.py          # [실행 전용] AI-Hub 71693 & 71379 Training/Validation 분할 일괄 전처리
├── reencode_pt_tokenizer.py        # [실행 전용] 기존 레거시 .pt를 Qwen2.5 토크나이저 + Whisper FP16 src_mel([1+Q, T])로 마이그레이션
├── train.py                        # [실행 전용] Stage 1 문장 단위 지도학습(SFT, 2단계 동결/차등 LR)
├── train_grpo.py                   # [실행 전용] Stage 2 GRPO 동시통역 강화학습
├── sampling_train.py               # [실행 전용] T4(15GB)~96GB 범용 5000개 비복원 샘플링 Stage 1 + Stage 2 통합 학습
├── train_16gb.py                   # [실행 전용] 16GB VRAM 로컬 GPU용 가상환경·bitsandbytes 자동 구축 + sampling_train Stage 1·2 실행
├── run.py                          # [실행 전용] 실시간 스트리밍 영어→한국어 음성·텍스트 추론
├── verify.py                       # [실행 전용] 통합 아키텍처 및 사전학습 Whisper+LLM 백본 이식 검증
├── requirements.txt                # 필수 의존성: torch, torchaudio(<2.9.0), soundfile, transformers, huggingface_hub
└── libs/                           # [코어 라이브러리 패키지]
    ├── __init__.py                 # PEP 562 지연 로드(Lazy Export) 공개 API
    ├── env.py                      # 가상환경 부트스트랩, 디바이스 설정, atomic_torch_save, 공통 CLI 인자
    ├── cli.py                      # 순수 표준 라이브러리 기반 CLI ArgumentParser 빌더
    ├── config.py                   # EDarchConfig (Qwen2.5-1.5B + Whisper-small + Mimi 기본 규격)
    ├── tokenizer.py                # HuggingFace LLM 토크나이저 어댑터(HFTokenizerAdapter) 및 레거시 마이그레이션 로더
    ├── layers.py                   # RMSNormFP32, NeoX RoPE, GQA, QK-Norm, SwiGLU, StepIndexed 모듈, KV 캐시
    ├── codec.py                    # 통합 WAV 로더/리샘플러, ExternalMimiCodec(kyutai/mimi), resolve_inference_codec
    ├── audio_encoder.py            # BlockCausalWhisperEncoder(정확 청크 스트리밍), AudioFrameProjector, Log-Mel, Mimi 초기화
    ├── model.py                    # EDarchModel (Whisper + Temporal LLM + Depformer, 2단계 동결/해제, GRPO 로그확률)
    ├── llm_backbone.py             # 사전학습 Whisper + HF LLM + Mimi 코드북 통합 로더(load_edarch_pretrained)
    ├── optim.py                    # AMP 컨텍스트, 8-bit/32-bit AdamW(3단 차등 LR), 코사인+정체 감쇠 스케줄러
    ├── alignment.py                # Inner Monologue 정밀 정렬(Energy VAD / Whisper / 벡터화 CTC Viterbi) 및 WavLM 화자 유사도
    ├── preprocessing_common.py     # 발화 구조체, 슬라이서, TTS, 타깃 한국어 Mimi 인코딩, 영어 Whisper Log-Mel 타임라인 조립기
    ├── dataset_parsing.py          # AI-Hub 71693·71379 Training/Validation 탐색 및 병렬 JSON 파서
    ├── dataset_builder.py          # Training/Validation 저메모리 배치 분할 .pt 변환 빌더 (run_preprocess_datasets)
    ├── reencode.py                 # 레거시 .pt(ko_spm.model / [1+2Q, T]) -> Qwen2.5 + src_mel([1+Q, T]) 마이그레이션 엔진
    ├── training.py                 # 5000개 비복원 샘플러, 2단계 SFT + 3단 차등 LR, SpecAugment, Stage 1 루프
    ├── grpo_rollout.py             # GRPOPromptDataset(src_mel), 배치 병렬 스트리밍 롤아웃, BLEU·LAAL 보상 평가기
    ├── grpo.py                     # GRPO Clipped Surrogate 정책 손실 + Schulman k3 KL 및 Stage 2 루프
    └── streaming.py                # EDarchStreamingGenerator(Whisper KV 캐시 + 타깃 링 버퍼), 실시간 추론, 무결성 검증
```

---

## 2. 통합 데이터 & 아키텍처 규격

### 2.1 `.pt` 샘플 규격 (`codes: [1 + Q, T]` + `src_mel: [n_mels, 8 * T]`)
- **`src_mel` (`float16`, `[80, 8 * T]`)**: 16kHz 영어 원문 오디오에서 추출한 100Hz Whisper Log-Mel 스펙트로그램 (`openai/whisper-large-v3-turbo` 사용 시 128채널).
- **`codes[0]` (`1`개 스트림)**: 타깃 한국어 텍스트 토큰 (**Inner Monologue**, `Qwen/Qwen2.5-1.5B` 토크나이저). 대기 프레임은 `text_pad_id(151662)`, 종료 프레임은 `text_eos_id(151643)`.
- **`codes[1..Q]` (`Q=8`개 스트림)**: 타깃 한국어 음성의 `kyutai/mimi` RVQ 코드북 (`1`: Semantic, `2..Q`: Acoustic).
- **Acoustic Delay 패턴 (`cfg.delays`)**: `[0, 0, 1, 1, ..., 1]` (텍스트·Semantic은 지연 `0`, Acoustic 코드북은 `1`프레임 지연).
- **하위 호환성**: 기존 `[1 + 2Q, T]` 포맷의 `.pt`도 `reencode_pt_tokenizer.py --add-whisper-mel`로 `[1 + Q, T] + src_mel`로 변환할 수 있으며, 로더 역시 두 스트림 크기를 모두 자동 호환합니다.

### 2.2 통합 스트리밍 데이터 흐름

```mermaid
flowchart LR
    EN_WAV["영어 음성 입력 (320ms 청크)"] --> MEL["Whisper Log-Mel (100Hz, 80ch)"]
    MEL --> WHISPER["Block-Causal Whisper 인코더 (KV 캐시, 50Hz)"]
    WHISPER --> PROJ["AudioFrameProjector (50Hz -> 12.5Hz, 4프레임 압축)"]
    PROJ -->|"연속 오디오 임베딩 합산"| LLM["Temporal Transformer (Qwen2.5-1.5B 백본)"]
    LLM -->|"Inner Monologue (80ms)"| KO_TXT["한국어 텍스트 토큰"]
    LLM -->|"은닉 상태 z_t"| DEP["Depformer (4층, Mimi 코드북 초기화)"]
    KO_TXT --> DEP
    DEP -->|"한국어 RVQ 코드북 Q개"| MIMI["kyutai/mimi 디코더"]
    MIMI --> KO_WAV["한국어 음성 출력 (24kHz WAV)"]
```

---

## 3. 실행 방법 (Quick Start)

모든 스크립트는 **Block-Causal Whisper(`openai/whisper-small`) + `Qwen/Qwen2.5-1.5B` + `kyutai/mimi`**가 기본값으로 설정되어 있습니다. 현재 파이썬 환경에서 바로 실행하려면 `--no-venv`를 추가하세요.

### 3.1 아키텍처 & 풀 사전학습 하이브리드 이식 검증 (`verify.py`)
```powershell
# 빠른 합성 아키텍처·2단계 역전파·청크 스트리밍 무결성 검증
python verify.py --no-venv

# 실제 풀 사전학습 하이브리드(LLM + Whisper + Mimi) 가중치 로드 및 이식까지 검증
python verify.py --no-venv --verify-pretrained `
    --llm_backbone Qwen/Qwen2.5-1.5B --src_audio_encoder openai/whisper-small --init_mimi_codebooks kyutai/mimi
```

### 3.2 데이터셋 전처리 & 기존 `.pt` 마이그레이션
```powershell
# (A) 신규 전처리: Qwen2.5 토크나이저 + Whisper FP16 src_mel + 한국어 Mimi 코드북([1+Q, T]) 자동 생성
python preprocess_datasets.py --no-venv --dir-71693 D:\data --dir-71379 D:\data2 --output-dir E:\preprocessed_qwen_whisper

# (B) 이미 기존 SentencePiece(ko_spm.model)로 전처리한 .pt가 있는 경우 고속 마이그레이션
python reencode_pt_tokenizer.py --no-venv `
    --src-dir E:\preprocessed_edarch --out-dir E:\preprocessed_qwen_whisper `
    --old-tokenizer E:\preprocessed_edarch\ko_spm.model --add-whisper-mel
```

### 3.3 T4(15GB)~96GB 범용 통합 학습 (`sampling_train.py` — 풀 사전학습 하이브리드 단일 모드)
이 시스템은 **풀 사전학습 하이브리드**(`--llm_backbone Qwen/Qwen2.5-1.5B --src_audio_encoder openai/whisper-small --init_mimi_codebooks kyutai/mimi`) 단일 실행 모드만 지원하며, 별도 인자를 생략해도 세 모델이 기본값으로 자동 로드됩니다.
- **Stage 1a (초기 1에폭)**: LLM + Whisper 동결 → `AudioFrameProjector`·`Depformer`·텍스트 헤드 워밍업
- **Stage 1b (2에폭 이후)**: LLM 차등 LR(`0.15x`) + Whisper 상위 2층(`0.05x`) 전체 SFT → 수렴 게이트 통과 시 Stage 2 GRPO 자동 진행

```bash
python sampling_train.py --no-venv \
    --llm_backbone Qwen/Qwen2.5-1.5B \
    --src_audio_encoder openai/whisper-small \
    --init_mimi_codebooks kyutai/mimi \
    --src_loc "/content/drive/MyDrive/preprocessed_qwen_whisper" \
    --cp_loc "/content/drive/MyDrive/edarch_checkpoints/epochs" \
    --save_loc "/content/drive/MyDrive/edarch_checkpoints/EDarch_ckpt.pt"
```

#### 16GB VRAM 로컬 GPU (`train_16gb.py`)
RTX 4060 Ti / 4070 Ti Super / 4080 등 16GB 환경에서 가상환경·`bitsandbytes` 설치부터 위 `sampling_train.py`의 Stage 1 + Stage 2까지 한 번에 실행합니다. BF16 마스터 가중치, OS별 8-bit AdamW(Windows `AdamW8bit` / Linux `PagedAdamW8bit`), Gradient Checkpointing, CUDA 할당자 단편화 방지, Windows 콘솔 QuickEdit 해제를 기본 적용합니다. 사전학습 모델 인자(`--llm_backbone` 등)는 `sampling_train.py`와 같은 기본값을 씁니다.

```powershell
python train_16gb.py --src-loc E:\preprocessed_qwen_whisper            # Stage 1 SFT + 수렴 시 Stage 2 GRPO
python train_16gb.py --src-loc E:\preprocessed_qwen_whisper --stage sft
python train_16gb.py --src-loc E:\preprocessed_qwen_whisper --stage grpo
```
> `--demo`(합성 데이터) 모드는 사전학습 하이브리드 구조로 바뀌면서 지원되지 않습니다. 16GB에서의 실제 메모리 사용량은 새 구조로 다시 확인이 필요합니다.

### 3.4 Stage 1 단독 SFT (`train.py`) & Stage 2 단독 GRPO (`train_grpo.py`)
```powershell
# Stage 1 단독 SFT
python train.py --no-venv --data-dir E:\preprocessed_qwen_whisper\train `
    --val-data-dir E:\preprocessed_qwen_whisper\val `
    --grad-checkpointing --batch-size 2 --grad-accum-steps 16 --epochs 10

# Stage 2 단독 GRPO
python train_grpo.py --no-venv --init-from ./EDarch_ckpt.pt `
    --data-dir E:\preprocessed_qwen_whisper\train --val-data-dir E:\preprocessed_qwen_whisper\val `
    --grad-checkpointing --group-size 4 --kl-coef 0.04 --lr 1e-5 --epochs 2 `
    --save-path ./EDarch_grpo_ckpt.pt
```

### 3.5 실시간 스트리밍 추론 (`run.py`)
```powershell
python run.py --no-venv --checkpoint ./EDarch_ckpt_best.pt `
    --input-wav ./sample_en.wav --output-wav ./outputs/EDarch_out.wav
```

---

## 4. 파이썬 라이브러리 직접 임포트 예시

```python
from libs import (
    EDarchConfig,
    EDarchModel,
    EDarchStreamingGenerator,
    ExternalMimiCodec,
    load_edarch_pretrained,
    load_korean_tokenizer,
    run_preprocess_datasets,
)
```
