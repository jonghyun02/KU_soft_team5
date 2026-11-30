# 🎙️ AI Auto-Dubbing Pipeline (`EN ➔ KO` Dedicated Edition with `PS-TTS` Reranker)

> **원화자 음색 복제(Voice Cloning) · 모음 DTW 입모양 동기화(PS-TTS) · 발화 길이 자동 보정(Batch Ping-Pong) 기반 영어 ➔ 한국어 완전 자동 더빙 파이프라인**  
> **☁️ Cloud Training:** Google Colab Tesla T4 (`15GB VRAM`) — Dynamic Bucket Batching & Cosine Annealing LR  
> **💻 Local Inference:** 저사양 로컬 GPU (`4GB VRAM`, Peak `≤ 2.65GB`) — Strict Sequential Unload & Zero-VRAM PS-Reranker

---

## 📌 프로젝트 소개 (Overview)

본 프로젝트는 **영어(EN) 강의, 인터뷰, 유튜브 정보성 영상**을 입력받아 사람의 수동 개입 없이 **원화자의 목소리 톤(Timbre), 배경음악(BGM), 발화 타이밍(Isochronous Sync), 그리고 시각적 입모양 모음 흐름(Phonetic Synchronization)을 그대로 유지한 한국어(KO) 더빙 영상(`.mp4`)**을 자동 생성하는 End-to-End 파이프라인입니다.

특히 일반적인 오픈소스 더빙 파이프라인이 요구하는 고사양 GPU(16GB~24GB VRAM) 장벽을 깨고, **Google Colab 무료 T4(15GB VRAM)에서 파인튜닝**한 경량 가중치를 가져와 **로컬 4GB VRAM 환경(GTX 1650, RTX 3050 Laptop 등)에서 OOM(Out-of-Memory) 없이 추론**할 수 있도록 설계되었습니다.

![Architecture Flow](docs/architecture_flow.svg)

---

## ✨ 핵심 기술 특징 (Key Features)

1. **🛡️ 4GB VRAM 로컬 추론 보장 (`VRAMGuard` & Strict Sequential Isolation)**
   * 절대 2개 이상의 AI 모델을 동시에 VRAM에 올리지 않습니다.
   * 각 단계가 끝날 때마다 모델을 CPU로 내리고 `gc.collect()` 및 `torch.cuda.empty_cache()`를 강제 호출하여 **전 구간 Peak VRAM을 2.65GB 이하**로 억제합니다.
   * 모든 중간 결과는 디스크의 중앙 체크포인트 허브(`workspace/dubbing_manifest.json`)에 기록되어 언제든 중단된 단계부터 이어하기(`Resume`)가 가능합니다.

2. **👄 PS-TTS 논문 기반 `Zero-VRAM Multi-Candidate PS-Reranker` (`pstts/` & Stage 3 통합)**
   * GIST·AunionAI의 **PS-TTS 논문(arXiv:2604.09111 v4)**이 제시한 다목적 동기화 알고리즘을 **GPU VRAM 소모 `0 MB` (100% CPU)**로 경량화하여 Stage 3 번역기에 통합했습니다.
   * LLM(`Qwen2.5-3B`)이 문장당 $K=3$개의 한국어 구어체 패러프레이징 후보를 생성하면, `ZeroVRAMPSReranker`가 다음 3가지 점수를 결합해 최적의 후보 1개를 자동 채택합니다:
     $$\text{Score}(k) = \alpha \cdot S_{\text{iso}}(k) + \beta \cdot S_{\text{ps}}(k) + \gamma \cdot S_{\text{sem}}(k)$$
     * **$S_{\text{iso}}$ (등시성 & 문장 내 호흡 일치도):** 목표 한국어 음절 수 오차율 + 문장 내부 쉼표(`,`) 호흡 위치 비율 일치도
     * **$S_{\text{ps}}$ (영↔한 모음 2D 조음 공간 DTW 입모양 동기화):** 영어 모음(ARPAbet)과 한국어 중성(모음 21종)의 **[개구도(입 벌림) $\times$ 원순성(입술 둥글림)]** 2D 유클리드 거리 기반 DTW 최적 정렬 점수
     * **$S_{\text{sem}}$ (Zero-VRAM 의미 보존):** 필수 전문용어(`glossary`) 보존율 + 숫자 보존율 + 다중 후보 간 MBR 핵심 어간 합의도 + 강의 구어체 종결어미 자연스러움

3. **🏓 4GB VRAM 전용 `Batch Ping-Pong` 번역 ↔ TTS 자가 보정 루프**
   * LLM(`~2.35GB`)과 TTS(`~2.60GB`)의 동시 적재를 피하면서도 문장별 모델 로드/언로드 I/O 병목을 없애기 위해 **전체 세그먼트 일괄 교차 스왑(Batch Ping-Pong)** 구조를 적용했습니다.
   * **Pass 1 (LLM 단독 + PS-TTS 리랭킹):** 전체 영어 세그먼트마다 $K=3$개 후보 생성 후 PS-Reranker로 최고점 한국어 대사 확정 ➔ LLM 언로드 (`VRAM 0GB`)
   * **Pass 2 (TTS 단독):** 전체 문장 한국어 음성 일괄 합성 후 허용 발화 시간 대비 비율($R = T_{\text{tts}} / T_{\text{allow}}$) 측정 ➔ TTS 언로드 (`VRAM 0GB`)
   * **Pass 3 (초과 구간 핀포인트 재보정):** 길이 초과($R > 1.20$) 세그먼트만 모아서 LLM 재로드 후 축약 재번역 & 리랭킹 ➔ TTS 재합성 (최대 2회)

4. **🔢 EN ➔ KO 전용 한국어 실제 발화 음절 정밀 계산기 (`count_korean_dubbing_syllables`)**
   * 단순 문자열 길이(`len()`)가 아니라 실제 성우/TTS가 입으로 소리 내어 읽는 **음운론적 한국어 발화 음절 수**를 계산합니다.
   * 순수 한글(`[가-힣]`, 1음절) + 영문 대문자 기술 약어(`AI`→2음절, `LLM`/`GPU`/`CPU`/`VRAM`/`API`/`TTS`→3음절) + 아라비아 숫자 및 기호(`2026`→*이천이십육* 5음절, `3.14`→*삼점일사* 4음절, `%`→*퍼센트* 3음절)를 합산하여 싱크 오차를 원천 방지합니다.

5. **🎯 무개입 최적 참조 음성 자동 추출기 (`AutoRefSelector`) & 방송 표준 마스터링 (`Sidechain Ducking`)**
   * 분리된 순수 영어 보컬 트랙에서 `4.0~9.0초 길이` + `단일 화자 비중첩` + `클리핑 없음` + `최고 SNR(신호 대 잡음비)` 조건을 만족하는 클립을 자동 선정해 화자별 레퍼런스 오디오(`ref_SPEAKER_00.wav`)로 등록합니다.
   * `pyrubberband`로 피치 왜곡 없이 발화 길이를 맞추고, `pyloudnorm`으로 더빙 보컬을 **`-16.0 LUFS`**로 정규화한 뒤, 대사 구간에서만 원본 배경음 볼륨을 **`-6dB` 자동 감쇄(Sidechain Ducking)**하여 최종 영상으로 합칩니다.

6. **☁️ Colab T4 (15GB VRAM) 다이나믹 배치 & 코사인 스케줄링 파인튜닝**
   * **Dynamic Batching:** 토큰 길이 버킷(`DynamicTokenBudgetBatchSampler`, `max_tokens=4096`) 및 오디오 재생 길이 버킷(`DynamicAudioBucketBatchSampler`, `max_batch_duration=48.0s`)으로 제로 패딩 손실을 최소화합니다.
   * **Dynamic Cosine LR Scheduler:** 선형 웜업(Warmup) 후 코사인 어닐링 곡선을 따라 최소 학습률 하한선(`min_lr_ratio=0.05`)까지 동적으로 학습률을 감쇠시킵니다.
   * **검증된 오픈 데이터셋 자동 연동:** Hugging Face의 TED 영-한 강연 데이터셋(`msarmi9/korean-english-multitarget-ted-talks-task`)과 한국어 음성 데이터셋(`Bingsu/zeroth-korean`)을 자동 다운로드하여 파인튜닝한 뒤 로컬 4GB용 가중치(`.gguf`, `.pth`, `.ckpt`)로 추출합니다.

---

## 📊 단계별 기술 스택 및 4GB VRAM 메모리 예산표

| 단계 | 담당 모듈 | 선정 모델 및 엔진 (EN ➔ KO 최적화) | 연산 장치 | Peak VRAM | 단계 종료 후 상태 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | [`s0_media.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s0_media.py) | `FFmpeg` (무손실 비디오 분리 & 44.1kHz WAV 추출) | CPU | **0 MB** | 디스크 저장 |
| **Stage 1-A** | [`s1_preprocess.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s1_preprocess.py) | `Demucs (htdemucs)` FP16, `segment=8s`, `shifts=0` | GPU | **~ 1,450 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 1-B** | [`s1_preprocess.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s1_preprocess.py) | `Silero VAD` (ONNX CPU) + `ECAPA-TDNN` (FP16) | CPU + GPU | **~ 750 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 2** | [`s2_stt_ref.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s2_stt_ref.py) | `Faster-Whisper (large-v3-turbo)` `int8_float16` (`lang="en"`) | GPU | **~ 2,350 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 3** | [`s3_translator.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s3_translator.py)<br>+ [`pstts/`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/pstts/ps_comet_reranker.py) | `Qwen2.5-3B-EN2KO` (`GGUF Q4_K_M`, $K=3$ 후보 생성)<br>+ `ZeroVRAMPSReranker` (모음 DTW + 호흡 + 의미 리랭킹) | GPU<br>+ CPU | **~ 2,350 MB**<br>*(Reranker: 0 MB)* | 일괄 번역 & 리랭킹 후 **0 MB** |
| **Stage 4** | [`s4_tts_sync.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s4_tts_sync.py) | `GPT-SoVITS v2` (`is_half=True` FP16, Cross-lingual `en➔ko`) | GPU | **~ 2,600 MB** | 일괄 합성 (초과 시 Ping-Pong) 후 **0 MB** |
| **Stage 5** | [`s5_post_mix.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s5_post_mix.py) | `pyrubberband` + `pyloudnorm` (`-16 LUFS`) + `pydub` + `FFmpeg` | CPU | **0 MB** | 최종 `output_dubbed.mp4` 생성 |

---

## 📂 디렉토리 구조 (Project Structure)

```text
jang1/
├── README.md                           # 프로젝트 종합 가이드 (본 문서)
├── requirements.txt                    # 로컬 4GB VRAM 추론 환경 Python 의존성 패키지
├── main.py                             # 전체 더빙 파이프라인 CLI 실행 엔트리포인트
├── docs/
│   ├── ARCHITECTURE.md                 # 상세 기획서 및 아키텍처 명세서 (v2.1 EN->KO 전용)
│   └── architecture_flow.svg           # Figma 드래그 앤 드롭 호환 고해상도 벡터 아키텍처 흐름도
├── configs/
│   ├── inference_4gb_vram.yaml         # 로컬 4GB VRAM 추론 전용 설정 (PS-TTS 리랭커 설정 포함)
│   └── train_colab_t4.yaml             # Colab T4 (15GB VRAM) 다이나믹 배치 & 코사인 LR 학습 설정
├── notebooks/
│   ├── colab_t4_train_llm.ipynb        # [Colab T4] TED 영-한 데이터셋 기반 Qwen2.5-3B QLoRA 학습 & GGUF 추출
│   └── colab_t4_train_tts.ipynb        # [Colab T4] 공식 프리트레인 + 원화자/Zeroth-Korean 기반 GPT-SoVITS v2 FP16 학습
├── pstts/                              # 🔥 PS-TTS 논문(arXiv:2604.09111v4) 기반 Zero-VRAM 리랭킹 패키지
│   ├── __init__.py
│   ├── PSTTS_FUTURE_ROADMAP.md         # PS-TTS 통합 고도화 아키텍처 및 수식 명세서
│   ├── phonetic_dtw.py                 # 영-한 모음 2D 조음 공간(개구도/원순성) 추출기 및 DTW 정렬 엔진
│   ├── ps_comet_reranker.py            # [길이/호흡(S_iso) + 모음DTW(S_ps) + 의미(S_sem)] 다중 후보 리랭커
│   └── demo_prototype.py               # PS-TTS 리랭킹 단독 실행 및 검증 데모 스크립트
├── src/
│   ├── __init__.py
│   ├── schema.py                       # dubbing_manifest.json Pydantic 데이터 스키마 (PS-TTS 점수 포함)
│   ├── pipeline.py                     # Stage 0~5 순차 실행 및 Batch Ping-Pong 오케스트레이터
│   ├── stages/
│   │   ├── s0_media.py                 # [Stage 0] FFmpeg 오디오 추출 및 최종 비디오 무손실 Muxing
│   │   ├── s1_preprocess.py            # [Stage 1] Demucs 8초 청크 음원 분리 + CPU VAD + 화자 분리
│   │   ├── s2_stt_ref.py               # [Stage 2] Faster-Whisper INT8 영어 STT, 문장 병합, AutoRefSelector
│   │   ├── s3_translator.py            # [Stage 3] EN->KO K-후보 번역 및 ZeroVRAMPSReranker 통합 모듈
│   │   ├── s4_tts_sync.py              # [Stage 4] GPT-SoVITS v2 FP16 일괄 음성 합성 및 길이 비율(R) 평가기
│   │   └── s5_post_mix.py              # [Stage 5] pyrubberband 배속 보정, -16 LUFS 정규화, BGM Sidechain Ducking
│   └── utils/
│       ├── vram_manager.py             # 4GB VRAM 보호용 가비지 컬렉션 & CUDA 캐시 강제 초기화 가드 (VRAMGuard)
│       └── audio_metrics.py            # 한국어 실제 발화 음절 계산기, SNR 품질 측정, 무음 트리밍 유틸리티
├── models/                             # Colab T4에서 학습/추출된 경량 모델 가중치 배치 폴더
│   ├── qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf  (~1.95 GB)
│   ├── speaker_sovits_fp16.pth               (~75 MB)
│   └── speaker_gpt_fp16.ckpt                 (~150 MB)
└── workspace/                          # 런타임 작업 폴더 (자동 생성)
    ├── input/                          # 원본 영어 영상 배치
    ├── temp/                           # 단계별 중간 오디오 (vocals, no_vocals, refs, tts_raw, tts_synced)
    ├── output/                         # 최종 한국어 더빙 영상 출력
    └── dubbing_manifest.json           # 중앙 체크포인트 및 메타데이터 매니페스트
```

---

## 📥 입출력(Input / Output) 형식 상세 명세

### 1. 전체 파이프라인 (`main.py`) 입출력 형식

#### ▶ 입력 (Input)
1. **원본 영어 동영상 파일 (`--input`):** `.mp4`, `.mkv`, `.mov` 등 FFmpeg가 지원하는 모든 비디오 파일
2. **사전 학습된 경량 가중치 3종 (`models/` 폴더):**
   * `models/qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf` (영➔한 길이 제약 번역 LLM, ~1.95 GB)
   * `models/speaker_sovits_fp16.pth` (GPT-SoVITS v2 음색 가중치, ~75 MB)
   * `models/speaker_gpt_fp16.ckpt` (GPT-SoVITS v2 운율 가중치, ~150 MB)
3. **설정 파일 (`--config`):** [`configs/inference_4gb_vram.yaml`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/configs/inference_4gb_vram.yaml)

#### ▶ 출력 (Output)
| 구분 | 출력 파일 경로 | 데이터 형식 및 상세 내용 |
| :--- | :--- | :--- |
| **🎬 최종 한국어 더빙 영상** | `workspace/output/output_dubbed.mp4` | • **비디오:** 원본 비디오 스트림 100% 무손실 복사 (`-c:v copy`)<br>• **오디오:** `-16 LUFS` 정규화 한국어 더빙 보컬 + 대사 구간 `-6dB` 더킹된 원본 BGM (`AAC 256kbps`, `44.1kHz Stereo`) |
| **📋 중앙 매니페스트 JSON** | `workspace/dubbing_manifest.json` | 세그먼트별 타임스탬프, 영어 원문, **LLM이 생성한 $K$개의 후보 리스트(`translation_candidates`), PS-TTS 리랭킹 점수(`ps_iso_score`, `ps_vowel_dtw_score`, `ps_semantic_score`, `ps_total_score`)**, 채택된 한국어 대사, TTS 합성 길이 비율($R$), 배속 비율이 모두 기록된 JSON |
| **🎵 분리된 보컬/배경음** | `workspace/temp/s1_preprocess/htdemucs/raw_44k/vocals.wav`<br>`.../no_vocals.wav` | Stage 1(`Demucs`)에서 분리된 순수 영어 보컬과 배경음/효과음 트랙 (`44.1kHz WAV`) |
| **🎙️ 원화자 참조 음성** | `workspace/temp/s2_refs/ref_SPEAKER_00.wav` | Stage 2(`AutoRefSelector`)가 원본에서 자동 추출한 최고 SNR 클린 참조 음성 (4~9초 `WAV`) |

#### ▶ `dubbing_manifest.json` 세그먼트 출력 예시
```json
{
  "segment_id": 1,
  "speaker_id": "SPEAKER_00",
  "start_sec": 2.1,
  "end_sec": 6.6,
  "orig_duration_sec": 4.5,
  "allowed_duration_sec": 4.5,
  "source_text": "In this lecture, we will explore how self-attention works inside a transformer.",
  "target_char_budget": 22,
  "translation_candidates": [
    "이번 강의에선, 트랜스포머의 셀프 어텐션 원리를 알아볼게요.",
    "트랜스포머 속 셀프 어텐션 원리를 지금부터 살펴보겠습니다.",
    "오늘은 트랜스포머의 셀프 어텐션 작동 방식을 알아보겠습니다."
  ],
  "translated_text": "이번 강의에선, 트랜스포머의 셀프 어텐션 원리를 알아볼게요.",
  "actual_char_count": 25,
  "ps_iso_score": 0.8852,
  "ps_vowel_dtw_score": 0.8595,
  "ps_semantic_score": 0.9549,
  "ps_total_score": 0.8936,
  "tts_attempts": 1,
  "duration_ratio": 1.04,
  "time_stretch_rate": 1.04
}
```

---

### 2. PS-TTS 리랭커 모듈 (`pstts/`) 단독 입출력 형식

`pstts` 패키지는 Stage 3 내부에서 자동으로 호출될 뿐만 아니라, 파이썬 코드에서 단독으로도 사용할 수 있습니다.

* **입력 (`ZeroVRAMPSReranker.rerank`):**
  * `source_en` (`str`): 원본 영어 문장
  * `candidates_ko` (`List[str]`): 평가할 $K$개의 한국어 번역 후보 리스트
  * `allowed_duration_sec` (`float`): 허용 발화 시간(초)
  * `glossary` (`Dict[str, str]`, 선택): 영-한 필수 전문용어 사전
* **출력 (`List[CandidateScore]`):**
  * `total_score` 내림차순으로 정렬된 `CandidateScore` 리스트 (`results[0]`이 최종 1위 후보)

---

## 🚀 실행 방법 (How to Run)

### 1. 환경 설치 (로컬 4GB VRAM PC)

```powershell
# 1. FFmpeg 설치 (Windows Winget 예시)
winget install Gyan.FFmpeg

# 2. Python 가상환경 생성 및 패키지 설치
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Colab T4에서 가중치 파인튜닝 및 로컬 `models/` 배치

1. Google Colab(**런타임 유형: T4 GPU**)에서 아래 두 노트북을 실행합니다:
   * [`notebooks/colab_t4_train_llm.ipynb`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/notebooks/colab_t4_train_llm.ipynb) ➔ `qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf` (~1.95 GB) 생성
   * [`notebooks/colab_t4_train_tts.ipynb`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/notebooks/colab_t4_train_tts.ipynb) ➔ `speaker_sovits_fp16.pth` (~75 MB) & `speaker_gpt_fp16.ckpt` (~150 MB) 생성 (`gpt_sovits_en2ko_4gb_weights.zip`)
2. 다운로드한 파일들을 로컬 프로젝트의 `models/` 폴더 안에 넣어줍니다.

### 3. 전체 자동 더빙 파이프라인 실행 (`main.py`)

```powershell
# 영어 강의 영상을 입력받아 한국어 자동 더빙 영상 생성 (Stage 3에서 PS-TTS 리랭커 자동 작동)
python main.py `
  --input workspace/input/english_lecture.mp4 `
  --output workspace/output/korean_dubbed.mp4 `
  --source-lang en `
  --target-lang ko `
  --config configs/inference_4gb_vram.yaml

# 만약 기존 체크포인트(dubbing_manifest.json)를 무시하고 Stage 0부터 새로 실행하려면:
python main.py --input workspace/input/english_lecture.mp4 --output workspace/output/korean_dubbed.mp4 --no-resume
```

### 4. PS-TTS 모음 DTW & 다중 후보 리랭커 단독 데모 실행 (`pstts`)

외부 영상이나 무거운 모델 없이도 **영-한 모음 개구도/원순성 DTW 입모양 정렬 및 다중 후보 리랭킹 알고리즘**이 동작하는 과정을 즉시 터미널에서 확인할 수 있습니다:

```powershell
python -m pstts.demo_prototype
```

---

## ⚙️ 주요 설정 커스터마이징 ([`configs/inference_4gb_vram.yaml`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/configs/inference_4gb_vram.yaml))

* `stage3_translator.pstts_reranker.enabled`: 기본값 `true`. LLM이 생성한 $K$개 후보를 PS-TTS 리랭커로 평가해 최적의 입모양·호흡 후보를 선택합니다.
* `stage3_translator.pstts_reranker.num_candidates`: 기본값 `3`. 문장당 생성할 한국어 패러프레이징 후보 개수($K$)입니다.
* `stage3_translator.pstts_reranker.mode`:
  * `"closeup_interview"` (기본값): 인물 얼굴이 나오는 영상용 ($\alpha=0.40, \beta=0.35, \gamma=0.25$ — 모음 입모양 DTW 비중 강화)
  * `"lecture_slide"`: 슬라이드 중심 강의 영상용 ($\alpha=0.50, \beta=0.15, \gamma=0.35$ — 발화 길이 및 의미 정확도 최우선)
  * `"balanced"`: 균형 모드 ($\alpha=0.45, \beta=0.25, \gamma=0.30$)
* `stage3_translator.korean_syllable_rate_per_sec`: 기본값 `4.9` (초당 한국어 발화 음절 수).
* `stage5_post_mix.bgm_ducking.attenuation_db`: 기본값 `-6.0` dB (한국어 대사 구간 배경음 볼륨 감쇄량).
