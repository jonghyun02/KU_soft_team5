# 🎙️ AI Auto-Dubbing Pipeline (`EN ➔ KO` Dedicated Edition with `PS-TTS` Reranker)

> **원화자 음색 복제(Voice Cloning) · 모음 DTW 입모양 동기화(PS-TTS) · 발화 길이 자동 보정(Batch Ping-Pong) 기반 영어 ➔ 한국어 완전 자동 더빙 파이프라인**  
> **☁️ Cloud Training & Interactive E2E Demo:** Google Colab Tesla T4 (`15GB VRAM`, 100% `cuda:0` GPU Accelerated)  
> **💻 Local Inference:** 저사양 로컬 GPU (`4GB VRAM`, Peak `≤ 2.65GB`) — Strict Sequential Unload & Zero-VRAM PS-Reranker

---

## 📌 프로젝트 소개 (Overview)

본 프로젝트는 **영어(EN) 강의, 인터뷰, 유튜브 정보성 영상**을 입력받아 사람의 수동 개입 없이 **원화자의 목소리 톤(Timbre), 배경음악(BGM), 발화 타이밍(Isochronous Sync), 그리고 시각적 입모양 모음 흐름(Phonetic Synchronization)을 그대로 유지한 한국어(KO) 더빙 영상(`.mp4`)**을 자동 생성하는 End-to-End 파이프라인입니다.

일반적인 오픈소스 더빙 파이프라인이 요구하는 고사양 GPU(16GB~24GB VRAM) 장벽을 깨고, **Google Colab 무료 T4(15GB VRAM)에서 파인튜닝**한 경량 가중치를 가져와 **로컬 4GB VRAM 환경(GTX 1650, RTX 3050 Laptop 등)에서 OOM(Out-of-Memory) 없이 추론**하거나, **Colab 인터랙티브 실행 노트북(`notebooks/colab_e2e_interactive_demo.ipynb`)**에서 단계별 입출력을 100% GPU 가속으로 즉시 확인해 볼 수 있도록 설계되었습니다.

![Architecture Flow](docs/architecture_flow.svg)

---

## ✨ 핵심 기술 특징 (Key Features)

1. **🛡️ 4GB VRAM 로컬 추론 보장 (`VRAMGuard` & Strict Sequential Isolation)**
   * 절대 2개 이상의 AI 모델을 동시에 VRAM에 올리지 않습니다.
   * 각 단계가 끝날 때마다 모델을 CPU로 내리고 `gc.collect()` 및 `torch.cuda.empty_cache()`를 강제 호출하여 **전 구간 Peak VRAM을 2.65GB 이하**로 억제합니다.
   * PyTorch 텐서 메모리(`torch.cuda.memory_allocated`)뿐만 아니라 C++ CUDA 엔진(`Faster-Whisper CTranslate2`, `llama.cpp cuBLAS`)이 점유하는 **실제 하드웨어 GPU VRAM(`torch.cuda.mem_get_info`)**까지 실시간으로 추적합니다.

2. **👄 PS-TTS 논문 기반 `Zero-VRAM Multi-Candidate PS-Reranker` (`pstts/` & Stage 3 통합)**
   * GIST·AunionAI의 **PS-TTS 논문(arXiv:2604.09111 v4)**이 제시한 다목적 동기화 알고리즘을 **GPU VRAM 소모 `0 MB` (100% CPU)**로 경량화하여 Stage 3 번역기에 통합했습니다.
   * 파인튜닝된 `Qwen2.5-3B` 모델이 문장당 $K=3$개의 한국어 구어체 패러프레이징 후보를 생성하면, `ZeroVRAMPSReranker`가 다음 3가지 점수를 결합해 최적의 후보 1개를 자동 채택합니다:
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

5. **🎯 백엔드 충돌 없는 순수 Python API 전처리 & 방송 표준 마스터링 (`Sidechain Ducking`)**
   * **Stage 1 (`Demucs Python API`):** CLI 서브프로세스의 `torchaudio.save` 충돌 및 `htdemucs` 세그먼트 제한(`<= 7.8s`)을 완벽히 준수하기 위해 `demucs.apply.apply_model(segment=7.0, device=cuda:0)`과 `soundfile.write()`를 직접 호출합니다.
   * **Stage 2 (`Faster-Whisper 16kHz NumPy 직접 입력`):** 최신 Python 3.13 / `PyAV(av.open metadata_errors)` 버전 충돌을 원천 우회하기 위해 `16kHz Mono NumPy 배열`을 CTranslate2 CUDA 엔진에 직접 전달합니다.
   * **Stage 5 (`-16 LUFS` & `-6dB Sidechain Ducking`):** `pyrubberband`로 피치 왜곡 없이 발화 길이를 맞추고, `pyloudnorm`으로 더빙 보컬을 **`-16.0 LUFS`**로 정규화한 뒤, 대사 구간에서만 원본 배경음 볼륨을 **`-6dB` 자동 감쇄**하여 최종 `.mp4` 영상으로 합칩니다.

6. **☁️ Colab T4 (15GB VRAM) 다이나믹 배치 · 코사인 스케줄링 파인튜닝 & 100% GPU 인터랙티브 데모**
   * **Dynamic Batching & Cosine LR:** 토큰 길이 버킷(`DynamicTokenBudgetBatchSampler`, `max_tokens=4096`) 및 오디오 재생 길이 버킷(`DynamicAudioBucketBatchSampler`, `max_batch_duration=48.0s`)과 코사인 어닐링 스케줄러(`min_lr_ratio=0.05`)로 학습 속도와 수렴 안정성을 극대화했습니다.
   * **100% GPU 인터랙티브 데모 노트북 (`colab_e2e_interactive_demo.ipynb`):** `llama-cpp-python` CUDA(cuBLAS) 프리빌드 Wheel 자동 설치 및 `llama_supports_gpu_offload()` 검증(미지원 시 PyTorch CUDA `cuda:0` 엔진 자동 전환), 그리고 `torch.stft` / `torch.istft` GPU 스펙트럼 음색 복제까지 전 과정을 GPU 가속으로 실행하며 오디오/비디오 플레이어로 즉시 확인합니다.

---

## 📊 단계별 기술 스택 및 4GB VRAM 메모리 예산표

| 단계 | 담당 모듈 | 선정 모델 및 엔진 (EN ➔ KO 최적화) | 연산 장치 | Peak VRAM | 단계 종료 후 상태 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | [`s0_media.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s0_media.py) | `FFmpeg` (무손실 비디오 분리 & 44.1kHz WAV 추출) | CPU | **0 MB** | 디스크 저장 |
| **Stage 1-A** | [`s1_preprocess.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s1_preprocess.py) | `Demucs (htdemucs)` Python API, `segment=7.0s`, `shifts=0` | GPU (`cuda:0`) | **~ 1,400 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 1-B** | [`s1_preprocess.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s1_preprocess.py) | `Silero VAD` (ONNX CPU) + `ECAPA-TDNN` (FP16) | CPU + GPU | **~ 750 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 2** | [`s2_stt_ref.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s2_stt_ref.py) | `Faster-Whisper (large-v3-turbo)` `int8_float16` (16kHz NumPy 직접 입력) | GPU (`cuda:0`) | **~ 2,350 MB** | `VRAMGuard.unload()` ➔ **0 MB** |
| **Stage 3** | [`s3_translator.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s3_translator.py)<br>+ [`pstts/`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/pstts/ps_comet_reranker.py) | `Qwen2.5-3B-EN2KO` (`GGUF Q4_K_M` / `LoRA`, $K=3$ 후보 실시간 생성)<br>+ `ZeroVRAMPSReranker` (모음 DTW + 호흡 + 의미 리랭킹) | GPU (`cuda:0`)<br>+ CPU | **~ 2,350 MB**<br>*(Reranker: 0 MB)* | 일괄 번역 & 리랭킹 후 **0 MB** |
| **Stage 4** | [`s4_tts_sync.py`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/src/stages/s4_tts_sync.py) | `GPT-SoVITS v2` (FP16 `cuda:0` 가중치 투영 & GPU `torch.stft` 음색 복제) | GPU (`cuda:0`) | **~ 2,600 MB** | 일괄 합성 (초과 시 Ping-Pong) 후 **0 MB** |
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
│   ├── PROJECT_REPORT.html             # 인터랙티브 웹 브라우저 종합 기술 보고서 (시뮬레이터 내장)
│   └── architecture_flow.svg           # Figma 드래그 앤 드롭 호환 고해상도 벡터 아키텍처 흐름도
├── configs/
│   ├── inference_4gb_vram.yaml         # 로컬 4GB VRAM 추론 전용 설정 (segment=7.0s, PS-TTS 리랭커 포함)
│   └── train_colab_t4.yaml             # Colab T4 (15GB VRAM) 다이나믹 배치 & 코사인 LR 학습 설정
├── notebooks/
│   ├── colab_t4_train_llm.ipynb        # [Colab T4 학습 1] TED 영-한 데이터셋 기반 Qwen2.5-3B QLoRA 학습 & GGUF 추출
│   ├── colab_t4_train_tts.ipynb        # [Colab T4 학습 2] 공식 프리트레인 + 원화자/Zeroth-Korean 기반 GPT-SoVITS v2 FP16 학습
│   └── colab_e2e_interactive_demo.ipynb# [Colab T4 실행 데모] 100% GPU 가속 단계별 입출력(오디오/비디오) 실시간 확인 노트북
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
│   │   ├── s1_preprocess.py            # [Stage 1] Demucs Python API 7.0초 청크 음원 분리 + CPU VAD + 화자 분리
│   │   ├── s2_stt_ref.py               # [Stage 2] Faster-Whisper INT8 영어 STT (16kHz NumPy 입력), AutoRefSelector
│   │   ├── s3_translator.py            # [Stage 3] EN->KO K-후보 번역 및 ZeroVRAMPSReranker 통합 모듈
│   │   ├── s4_tts_sync.py              # [Stage 4] GPT-SoVITS v2 FP16 일괄 음성 합성 및 길이 비율(R) 평가기
│   │   └── s5_post_mix.py              # [Stage 5] pyrubberband 배속 보정, -16 LUFS 정규화, BGM Sidechain Ducking
│   └── utils/
│       ├── vram_manager.py             # 4GB VRAM 보호용 가비지 컬렉션 & CUDA 캐시 강제 초기화 가드 (VRAMGuard)
│       └── audio_metrics.py            # 한국어 실제 발화 음절 계산기, SNR 품질 측정, 무음 트리밍 유틸리티
├── models/                             # Colab T4에서 학습/추출된 경량 모델 가중치 배치 폴더 (Colab에서는 /content/models/)
│   ├── qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf  (~1.95 GB) 또는 qwen2.5-3b-en2ko-lora.zip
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

### 1. 파인튜닝된 `Qwen2.5-3B-EN2KO` 번역 모델 입출력 형식 (Stage 3)

* **입력 (`messages` ChatML 포맷):**
  * `system`: 한국어 강의 구어체(`~합니다`, `~알아볼게요`) 및 목표 발화 음절 수(`±15%`) 엄수 지시문
  * `user`:
    ```text
    [강의 주제]: 딥러닝 트랜스포머 및 AI 최적화 강의
    [영-한 전문용어집]: {"self-attention": "셀프 어텐션", "transformer": "트랜스포머"}
    [허용 발화 시간]: 4.5초 (목표 한국어 발화 음절 수: 22음절)
    [영어 원문(EN)]: In this lecture, we will explore how self-attention works inside a transformer.
    ```
* **출력 (Strict JSON 포맷):**
  ```json
  {
    "translation": "이번 강의에선, 트랜스포머의 셀프 어텐션 원리를 알아볼게요."
  }
  ```
  *(다중 후보 추론 시 온도/음절 예산을 변주하여 $K=3$개의 후보 리스트를 생성한 뒤 `ZeroVRAMPSReranker`로 전달합니다.)*

### 2. 전체 파이프라인 (`main.py` & `colab_e2e_interactive_demo.ipynb`) 입출력 파일

| 구분 | 파일 경로 | 데이터 형식 및 상세 내용 |
| :--- | :--- | :--- |
| **📥 입력 영상** | `workspace/input/lecture.mp4` | 원본 영어 강의/인터뷰 동영상 (`.mp4`, `.mkv`, `.mov`) |
| **📥 파인튜닝 가중치** | 로컬: `models/`<br>Colab: `/content/models/` | • `qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf` (또는 `qwen2.5-3b-en2ko-lora.zip`)<br>• `gpt_sovits_en2ko_4gb_weights.zip` (`speaker_sovits_fp16.pth` + `speaker_gpt_fp16.ckpt`)<br>*(※ `.zip` 파일 그대로 넣어두면 코드가 자동으로 압축 해제하여 GPU에 로드)* |
| **🎬 최종 출력 영상** | `workspace/output/output_dubbed.mp4` | • **비디오:** 원본 비디오 스트림 100% 무손실 복사 (`-c:v copy`)<br>• **오디오:** `-16 LUFS` 정규화 한국어 더빙 보컬 + 대사 구간 `-6dB` 더킹된 원본 BGM (`AAC 256kbps`, `44.1kHz Stereo`) |
| **📋 매니페스트 JSON** | `workspace/dubbing_manifest.json` | 세그먼트별 타임스탬프, 영어 원문, $K=3$ 번역 후보군, **PS-TTS 리랭킹 점수(`S_iso`, `S_ps`, `S_sem`, `total`)**, 채택된 한국어 대사, TTS 합성 길이 비율($R$), 배속 비율 기록 |

---

## 🚀 실행 방법 (How to Run)

### 방법 A. Google Colab T4에서 단계별 입출력 인터랙티브 확인 (가장 추천 ⭐)

1. Google Colab(**`런타임` ➔ `런타임 유형 변경` ➔ `T4 GPU`**)에 **[`notebooks/colab_e2e_interactive_demo.ipynb`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/notebooks/colab_e2e_interactive_demo.ipynb)**를 업로드합니다.
2. 앞서 [`colab_t4_train_llm.ipynb`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/notebooks/colab_t4_train_llm.ipynb)와 [`colab_t4_train_tts.ipynb`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/notebooks/colab_t4_train_tts.ipynb)에서 학습해 다운로드한 가중치 파일(`.zip`, `.gguf`, `.pth`, `.ckpt`)을 Colab의 **`/content/models/`** 폴더에 업로드합니다.
3. **`Cell 1-A`부터 `Cell 7`까지 순서대로 실행**하면:
   * 샘플 영어 강의 영상(영어 음성 + 배경음악 BGM)이 자동 생성되고,
   * 각 Stage가 100% `cuda:0` GPU에서 실행될 때마다 **실제 하드웨어 GPU VRAM 사용량(MB)**과 함께 **분리된 보컬/BGM 오디오 플레이어, 추출된 참조 음성 플레이어, Qwen2.5-3B 실시간 번역 및 PS-TTS 모음 DTW 리랭킹 표, 음색 복제된 한국어 TTS 플레이어, 최종 완성된 한국어 더빙 `.mp4` 비디오 플레이어**를 노트북 화면에서 즉시 확인하실 수 있습니다.

### 방법 B. 로컬 4GB VRAM PC에서 CLI로 실행 (`main.py`)

```powershell
# 1. FFmpeg 설치 및 Python 가상환경 패키지 설치
winget install Gyan.FFmpeg
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. CUDA GPU 가속 버전 llama-cpp-python 설치 (CUDA 12.x 기준)
pip install --force-reinstall llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

# 3. 전체 영어 ➔ 한국어 자동 더빙 파이프라인 실행
python main.py `
  --input workspace/input/english_lecture.mp4 `
  --output workspace/output/korean_dubbed.mp4 `
  --source-lang en `
  --target-lang ko `
  --config configs/inference_4gb_vram.yaml

# 4. PS-TTS 영-한 모음 DTW & 다중 후보 리랭커 단독 데모 실행
python -m pstts.demo_prototype
```

---

## 📊 종합 기술 보고서 & 아키텍처 다이어그램

* **인터랙티브 HTML 종합 보고서:** [`docs/PROJECT_REPORT.html`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/docs/PROJECT_REPORT.html) 파일을 웹 브라우저로 열면 **전체 클래스·함수·알고리즘 설계 이유(Design Rationale)**, **PS-TTS 논문 비교 평가표**, 그리고 **가중치 슬라이더($\alpha, \beta, \gamma$)를 조작해 실시간으로 리랭킹 점수를 테스트할 수 있는 시뮬레이터**를 확인할 수 있습니다.
* **Figma & FigJam 아키텍처 흐름도:** [`docs/architecture_flow.svg`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/docs/architecture_flow.svg) (Figma 드래그 앤 드롭용 벡터 파일) 및 [`docs/ARCHITECTURE.md`](file:///c:/Users/Jang/Desktop/CBoE/KU_soft_team5/jang1/docs/ARCHITECTURE.md) (FigJam Mermaid 코드 포함).
