# 🎙️ AI Auto-Dubbing Pipeline (`EN ➔ KO` Dedicated Edition with `PS-TTS` Reranker)

> **원화자 음색 복제(Voice Cloning) · 모음 DTW 입모양 동기화(PS-TTS) · 발화 길이 자동 보정(Batch Ping-Pong) 기반 영어 ➔ 한국어 완전 자동 더빙 파이프라인**  
> **☁️ Cloud Training & Interactive E2E Demo:** Google Colab Tesla T4 (`15GB VRAM`, `cuda:0` GPU Accelerated)  
> **💻 Local Inference:** 저사양 로컬 GPU (`4GB VRAM`, Peak `≤ 2.65GB`) — Strict Sequential Unload & Zero-VRAM PS-Reranker

---

## 📌 프로젝트 소개 (Overview)

본 프로젝트는 **영어(EN) 강의, 인터뷰, 정보성 영상**을 입력받아 수동 개입 없이 **원화자의 음색(Timbre), 배경음악(BGM), 발화 타이밍(Isochronous Sync), 시각적 입모양 모음 흐름(Phonetic Synchronization)을 유지한 한국어(KO) 더빙 영상(`.mp4`)**을 자동 생성하는 End-to-End 파이프라인입니다.

Google Colab T4(15GB VRAM)에서 파인튜닝한 경량 가중치를 사용하여 **로컬 4GB VRAM 환경에서 OOM(Out-of-Memory) 없이 추론**하거나, **Colab 인터랙티브 실행 노트북(`notebooks/colab_e2e_interactive_demo.ipynb`)**에서 단계별 입출력을 GPU 가속으로 즉시 검증할 수 있도록 설계되었습니다.

---

## 📊 단계별 기술 스택 및 4GB VRAM 메모리 예산표

| 단계 | 담당 모듈 | 선정 모델 및 엔진 (EN ➔ KO 최적화) | 연산 장치 | Peak VRAM | 단계 종료 후 상태 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | [`src/stages/s0_media.py`](src/stages/s0_media.py) | `FFmpeg` (무손실 비디오 분리 & 44.1kHz WAV 추출) | CPU | **0 MB** | `STAGE0_COMPLETED` |
| **Stage 1-A** | [`src/stages/s1_preprocess.py`](src/stages/s1_preprocess.py) | `Demucs (htdemucs)` Python API (`segment=7.0s`, `fp16=True`) | GPU (`cuda:0`) | **~ 1,400 MB** | `VRAMGuard.unload_model()` ➔ **0 MB** |
| **Stage 1-B** | [`src/stages/s1_preprocess.py`](src/stages/s1_preprocess.py) | 화자 프로파일 등록 및 초기화 | CPU | **0 MB** | `STAGE1_COMPLETED` |
| **Stage 2** | [`src/stages/s2_stt_ref.py`](src/stages/s2_stt_ref.py) | `Faster-Whisper (large-v3-turbo)` `int8_float16` + `AutoRefSelector` | GPU (`cuda:0`) + CPU | **~ 2,350 MB** | `VRAMGuard.unload_model()` ➔ **0 MB** |
| **Stage 3** | [`src/stages/s3_translator.py`](src/stages/s3_translator.py) + [`pstts/`](pstts/ps_comet_reranker.py) | `Qwen2.5-3B` / `EXAONE-7.8B` (`GGUF`, 2-Step 번역 + $K=3$ 후보) + `ZeroVRAMPSReranker` | GPU (`cuda:0`) + CPU | **~ 2,350 ~ 2,550 MB**<br>*(Reranker: 0 MB)* | `STAGE3_TRANSLATED` ➔ **0 MB** |
| **Stage 4** | [`src/stages/s4_tts_sync.py`](src/stages/s4_tts_sync.py) | `GPT-SoVITS v2 API` (또는 `edge-tts` + 멀티 레퍼런스 스펙트럼 적응) + `RVC v2` 포먼트 복원 | GPU (`cuda:0`) | **≤ 2,600 MB** | `STAGE4_SYNCED` (Ping-Pong 완료) ➔ **0 MB** |
| **Stage 5** | [`src/stages/s5_post_mix.py`](src/stages/s5_post_mix.py) | `pyrubberband` + 슬롯 중첩 방지 + `pyloudnorm` (`-16 LUFS`, `-1.5 dBTP`) + BGM 더킹 | CPU | **0 MB** | `STAGE5_COMPLETED` ➔ `COMPLETED` |

---

## 📂 디렉토리 구조 (Project Structure)

```text
jang1/
├── README.md                                 # 프로젝트 종합 가이드 및 전체 모듈·클래스·함수 상세 명세서
├── requirements.txt                          # 로컬 4GB VRAM 추론 환경 Python 의존성 패키지 목록
├── .gitignore                                # 캐시, 가상환경, 런타임 산출물, 대용량 가중치 Git 제외 규칙
├── main.py                                   # 전체 더빙 파이프라인 CLI 실행 엔트리포인트
├── configs/
│   ├── inference_4gb_vram.yaml               # 로컬 4GB VRAM 추론 설정 (Demucs, STT, 2-Step LLM, PS-TTS, TTS/RVC, 마스터링)
│   └── train_colab_t4.yaml                   # Colab T4 (15GB VRAM) LLM/TTS 다이나믹 배치 & 코사인 LR 학습 설정
├── notebooks/
│   ├── colab_t4_train_llm.ipynb              # [Colab T4 학습 1] TED 영-한 2-Step 멀티태스크 Qwen2.5-3B QLoRA & GGUF 추출
│   ├── colab_t4_train_tts.ipynb              # [Colab T4 학습 2] 화자 스펙트럼 음색 어댑터 학습 & GPT-SoVITS FP16 가중치 패키징
│   └── colab_e2e_interactive_demo.ipynb      # [Colab T4 실행 데모] GPU 가속 단계별 입출력(오디오/비디오) 확인 노트북
├── pstts/
│   ├── __init__.py                           # PS-TTS 패키지 공개 심볼 익스포트
│   ├── PSTTS_FUTURE_ROADMAP.md               # PS-TTS 통합 아키텍처 및 수식 설계 문서
│   ├── phonetic_dtw.py                       # 영-한 모음 2D 조음 공간(개구도·원순성) 추출 및 시간축 드리프트 보정 DTW 정렬기
│   ├── ps_comet_reranker.py                  # 길이/호흡(S_iso) + 모음DTW(S_ps) + 의미/용어(S_sem) 결합 Zero-VRAM 리랭커
│   └── demo_prototype.py                     # PS-TTS 리랭킹 단독 실행 및 검증 데모 스크립트
└── src/
    ├── __init__.py                           # 코어 패키지 버전 정의
    ├── schema.py                             # dubbing_manifest.json 중앙 상태 및 체크포인트 Pydantic 스키마
    ├── pipeline.py                           # Stage 0~5 순차 실행, 체크포인트 재개 및 Batch Ping-Pong 오케스트레이터
    ├── stages/
    │   ├── __init__.py
    │   ├── s0_media.py                       # [Stage 0] FFmpeg 무손실 비디오/오디오 Demuxing 및 최종 MP4 Muxing
    │   ├── s1_preprocess.py                  # [Stage 1] Demucs Python API 7.0초 청크 보컬/BGM 분리 및 화자 초기화
    │   ├── s2_stt_ref.py                     # [Stage 2] Faster-Whisper INT8 STT, 문장 병합/예산 산출, AutoRefSelector
    │   ├── s3_translator.py                  # [Stage 3] 2-Step 슬라이딩 윈도우 문맥 번역 및 PS-TTS 리랭커 통합 모듈
    │   ├── s4_tts_sync.py                    # [Stage 4] 다계층 TTS 합성 + RVC 성대 포먼트 복원 + 발화 길이 비율(R) 평가기
    │   └── s5_post_mix.py                    # [Stage 5] 타임 스트레칭, 중첩 방지 슬롯 배치, -16 LUFS 정규화, BGM 더킹 믹서
    └── utils/
        ├── __init__.py
        ├── vram_manager.py                   # GPU 하드웨어/PyTorch 피크 VRAM 감시 및 모델 언로드 생명주기 관리자
        └── audio_metrics.py                  # SNR 측정, 무음 트리밍, 한국어 실제 발화 음절 수 계산 유틸리티
```

---

## 📖 코드베이스 모듈 · 클래스 · 함수 상세 명세 (Code Reference)

코드 내 주석 없이도 전체 아키텍처와 모든 심볼의 동작을 파악할 수 있도록 파일별 역할과 클래스·메서드·함수를 상세히 정리했습니다.

### 1. 엔트리포인트 및 코어 오케스트레이션

#### 1.1 [`main.py`](main.py)
로컬 CLI 환경에서 더빙 파이프라인을 실행하기 위한 커맨드라인 엔트리포인트입니다.
* **`parse_args() -> argparse.Namespace`**: `--input`(`-i`), `--output`(`-o`), `--source-lang`(`-s`), `--target-lang`(`-t`), `--config`(`-c`), `--work-dir`(`-w`), `--no-resume` CLI 인자를 파싱합니다.
* **`main() -> int`**: 로깅 포맷을 초기화하고 `AutoDubbingPipeline` 인스턴스를 생성한 뒤 `pipeline.run()`을 호출해 전체 더빙 작업을 수행합니다.

#### 1.2 [`src/schema.py`](src/schema.py)
각 Stage가 GPU 모델을 언로드한 뒤 디스크(`dubbing_manifest.json`)를 통해 안전하게 상태를 주고받기 위한 Pydantic 데이터 모델들을 정의합니다.
* **`class GlobalContext(BaseModel)`**: 영상 전체의 주제 요약(`topic`)과 고유명사·전문용어 영-한 번역 사전(`glossary`)을 보관합니다.
* **`class SpeakerProfile(BaseModel)`**: 화자 ID(`speaker_id`), 발화 페르소나(`persona`), 대표 참조 음성 경로·텍스트·길이·SNR(`reference_audio_path`, `reference_text`, `reference_duration_sec`, `snr_db`), 멀티 레퍼런스 리스트(`multi_reference_audio_paths`, `multi_reference_texts`), 무손실 원본 추출 여부(`extracted_from_raw_audio`), 화자별 RVC 가중치 경로(`rvc_model_path`, `rvc_index_path`)를 저장합니다.
* **`class DubbingSegment(BaseModel)`**: 개별 발화 세그먼트의 타임스탬프(`start_sec`, `end_sec`, `orig_duration_sec`, `trailing_gap_sec`, `allowed_duration_sec`), 영어 원문(`source_text`), 목표 한국어 음절 예산(`target_char_budget`), 1차 의미 번역 초안(`draft_semantic_ko`), Step 2 패러프레이징 후보군(`translation_candidates`), 최종 채택 대사(`translated_text`, `actual_char_count`), PS-TTS 세부 점수(`ps_iso_score`, `ps_vowel_dtw_score`, `ps_semantic_score`, `ps_total_score`), 그리고 Stage 4/5 합성·동기화 메타데이터(`tts_attempts`, `raw_tts_path`, `rvc_refined_tts_path`, `raw_tts_duration_sec`, `duration_ratio`, `needs_retranslation`, `time_stretch_rate`, `synced_tts_path`, `final_start_sec`, `final_end_sec`)를 관리합니다.
* **`class DubbingManifest(BaseModel)`**: 작업 전체의 진행 단계(`current_stage`), 입출력 미디어 파일 경로들, `global_context`, `speakers`, `segments`를 통합 관리하는 최상위 매니페스트 모델입니다.
  * **`save(path)`**: 현재 매니페스트 상태를 UTF-8 JSON 파일로 직렬화하여 저장합니다.
  * **`load(path)`**: 디스크의 JSON 체크포인트 파일을 읽어 `DubbingManifest` 객체로 복원 및 검증합니다.

#### 1.3 [`src/pipeline.py`](src/pipeline.py)
Stage 0부터 Stage 5까지의 순차 실행, 중단 지점 재개(`resume`), 그리고 LLM↔TTS 교차 스왑 루프를 제어하는 메인 오케스트레이터입니다.
* **`class AutoDubbingPipeline`**:
  * **`__init__(config_path, work_dir="workspace")`**: YAML 설정을 로드하고 작업 폴더 및 Stage 0~5 프로세서 인스턴스를 초기화합니다(실제 AI 가중치는 각 Stage 실행 시점에만 지연 로드됨).
  * **`run(input_video, output_video, source_lang="en", target_lang="ko", job_id="dub_job_001", resume=True) -> DubbingManifest`**: `current_stage` 체크포인트 상태(`INIT` ➔ `STAGE0_COMPLETED` ➔ `STAGE1_COMPLETED` ➔ `STAGE2_COMPLETED` ➔ `STAGE3_TRANSLATED` ➔ `STAGE4_SYNCED` ➔ `STAGE5_COMPLETED` ➔ `COMPLETED`)에 따라 필요한 단계만 이어서 실행하고 단계마다 매니페스트를 저장합니다.
  * **`_run_batch_ping_pong_loop(manifest)`**: 4GB VRAM 한계를 지키기 위해 ① LLM 단독 로드 후 전체 문장 1차 번역 및 언로드(Pass 1), ② TTS/RVC 단독 로드 후 전체 문장 합성·길이 비율($R = T_{\text{tts}} / T_{\text{allow}}$) 평가 및 언로드(Pass 2), ③ 허용 비율을 초과한($R > 1.20$) 세그먼트만 모아 최대 `max_ping_pong_retries`회 동안 LLM 축약 재번역과 TTS 재합성을 교차 수행(Pass 3)합니다.

---

### 2. 파이프라인 스테이지 모듈 (`src/stages/`)

#### 2.1 [`src/stages/s0_media.py`](src/stages/s0_media.py) — Stage 0: 미디어 분리 및 패키징
FFmpeg를 호출해 비디오 재인코딩 손실 없이 오디오/비디오 스트림을 분리하고 재결합합니다(GPU VRAM 소모 0MB).
* **`class MediaProcessor`**:
  * **`__init__(config, work_dir)`**: 샘플레이트(`sample_rate_high`, 기본 44.1kHz), 비디오 코덱(`copy`), 출력 오디오 비트레이트(`256k`) 설정을 읽습니다.
  * **`demux_input_video(manifest) -> DubbingManifest`**: 입력 동영상에서 44.1kHz 2채널 무손실 PCM WAV(`raw_44k.wav`)와 오디오가 제거된 무음 비디오(`video_only.mp4`)를 분리 추출합니다.
  * **`mux_final_video(manifest, output_video_path) -> DubbingManifest`**: 무음 비디오 스트림(`-c:v copy`)과 Stage 5에서 마스터링된 최종 한국어 더빙 오디오(`AAC 256kbps`)를 결합하여 최종 `.mp4` 파일을 생성합니다.

#### 2.2 [`src/stages/s1_preprocess.py`](src/stages/s1_preprocess.py) — Stage 1: 음원 분리 및 전처리
원본 오디오를 보컬 트랙과 배경음(BGM/효과음) 트랙으로 분리하고 화자 프로파일을 초기화합니다.
* **`class AudioPreprocessor`**:
  * **`__init__(config, work_dir)`**: `stage1_preprocess` 설정을 보관합니다.
  * **`run(manifest) -> DubbingManifest`**: `VRAMGuard.stage_context` 보호 아래 `_separate_vocals_and_bgm()`과 `_detect_speakers()`를 순차 실행하고 매니페스트에 보컬/BGM 경로 및 `SpeakerProfile`을 등록합니다.
  * **`_separate_vocals_and_bgm(raw_wav, out_dir) -> Tuple[Path, Path]`**: `demucs` Python API(`get_model`, `apply_model`)를 직접 호출해 `htdemucs` 최대 허용 윈도우(7.8초) 이내인 `7.0초` 청크 단위로 FP16(`torch.autocast`) 추론을 수행하고, `soundfile`로 `vocals.wav`와 `no_vocals.wav`를 저장한 뒤 모델을 즉시 언로드합니다.
  * **`_detect_speakers(vocals_wav) -> List[str]`**: 화자 분리 설정을 바탕으로 활성 화자 ID 리스트(기본 `["SPEAKER_00"]`)를 반환합니다.

#### 2.3 [`src/stages/s2_stt_ref.py`](src/stages/s2_stt_ref.py) — Stage 2: INT8 영어 STT · 문장 병합 · 참조 음성 선택
분리된 영어 보컬을 전사하여 완결 문장 단위로 병합하고, 원화자 음색 복제에 사용할 최상위 클린 참조 음성들을 자동 추출합니다.
* **`class TranscriberAndRefSelector`**:
  * **`__init__(config, work_dir)`**: STT, 문장 병합기, 참조 음성 선택기 및 초당 목표 음절 속도(`4.9` 음절/초) 설정을 초기화합니다.
  * **`run(manifest) -> DubbingManifest`**: 보컬 전체 길이를 기록한 뒤 INT8 STT 전사, 문장 병합 및 음절 예산 산출, 멀티 참조 음성 추출을 차례로 실행합니다.
  * **`_transcribe_int8(vocals_path, source_lang) -> List[Dict]`**: 오디오를 16kHz 모노 NumPy 배열로 리샘플링하여 `Faster-Whisper`(`large-v3-turbo`, `int8_float16`)에 직접 전달해 타임스탬프와 영어 텍스트를 추출하고 즉시 모델을 언로드합니다.
  * **`_merge_sentences_and_budget(raw_segments, target_lang, total_audio_sec=0.0) -> List[DubbingSegment]`**: 문장 종결 부호가 없고 휴지 간격이 `max_pause_gap_sec`(`0.75초`) 미만인 동일 화자의 인접 조각들을 `12.0초` 상한 내에서 하나의 완결 문장으로 병합합니다. 이후 다음 발화(또는 영상 종료 시각)까지의 여백 중 50%(최대 `0.6초`)를 편입해 허용 발화 시간(`allowed_duration_sec`)과 목표 한국어 음절 수(`target_char_budget`)를 계산합니다.
  * **`_select_best_reference_audio(manifest, vocals_path)`**: 화자별로 `4~9초` 길이의 발화 중 SNR, 클리핑 여부, 평서문 보너스를 합산 평가합니다. 특히 보컬 대 배경음 에너지 비율(SIR)이 `min_raw_sir_db`(`22.0dB`) 이상인 구간은 Demucs 고주파 손실이 없는 `raw_44k.wav` 원본에서 직접 잘라내며, 상위 $K$개(기본 3개) 클립을 저장해 멀티 레퍼런스 음색 평균화를 지원합니다.

#### 2.4 [`src/stages/s3_translator.py`](src/stages/s3_translator.py) — Stage 3: 2-Step 문맥 번역기 & PS-TTS 리랭킹
영어 원문을 자연스러운 한국어 강의 구어체로 1차 번역한 뒤 목표 발화 음절 수에 맞춘 $K$개 패러프레이징 후보를 생성하고, `ZeroVRAMPSReranker`로 최적 대사를 확정합니다.
* **`class IsochronousTranslator`**:
  * **`__init__(config)`**: GGUF 모델 경로(3B 기본 모델 및 7B/8B 폴백 모델), 레이어 오프로딩 수, 슬라이딩 윈도우 크기, `ZeroVRAMPSReranker` 인스턴스를 초기화합니다.
  * **`_resolve_model_and_layers() -> tuple[str, int]`**: 7B/8B(`EXAONE-3.5-7.8B` 등) GGUF 파일이 존재하면 4GB VRAM 보호를 위해 부분 GPU 오프로딩(`n_gpu_layers=22`)을 선택하고, 3B 모델일 경우 전 레이어(`-1`) GPU 오프로딩을 반환합니다.
  * **`_load_llm() -> Any`**: 모델 파일 존재 여부를 검증한 뒤 `llama_cpp.Llama` 인스턴스를 로드합니다(미설치 또는 가중치 부재 시 안전하게 폴백 모드로 전환).
  * **`translate_all_batch(manifest) -> DubbingManifest`**: LLM을 1회 로드하여 전체 세그먼트에 대해 앞뒤 슬라이딩 윈도우 문맥 기반 Step 1 초안 생성 ➔ Step 2 음절 예산 패러프레이징 후보 생성 ➔ PS-TTS 리랭킹을 일괄 수행한 뒤 LLM을 즉시 언로드합니다.
  * **`shorten_overlong_batch(manifest, overlong_segments)`**: Stage 4 평가 결과 발화 길이가 초과된($R > 1.20$) 세그먼트들만 입력받아 축소된 음절 예산(`reduction_factor`)으로 재번역 후보를 생성하고 리랭킹을 다시 수행합니다.
  * **`_apply_pstts_reranking(seg, candidates, glossary)`**: `ZeroVRAMPSReranker.rerank()`를 호출해 1위 후보 텍스트와 음절 수, 세부 점수(`S_iso`, `S_ps`, `S_sem`, `total_score`)를 세그먼트에 기록합니다.
  * **`_step1_translate_semantic_context(...) -> str`**: 주제, 전문용어집, 이전/이후 문맥을 프롬프트로 구성해 글자 수 제약 없이 자연스러운 1차 한국어 구어체 번역문(`draft_ko`)을 생성합니다.
  * **`_step2_paraphrase_to_syllable_budget(...) -> List[str]`**: 1차 한국어 초안을 바탕으로 목표 음절 수(`target_syllables`)에 맞춘 $K$개의 구어체 후보 리스트를 생성하며, 초안 자체가 목표 음절 `±12%` 이내이면 후보군에 보존합니다.
  * **`_shorten_korean_candidates(...) -> List[str]`**: 초과 세그먼트의 기존 한국어 대사에서 불필요한 수식어·조사를 줄여 축약 목표 음절 수 이하의 후보 리스트를 생성합니다.
  * **`_parse_candidates_json(raw_content, fallback) -> List[str]`**: LLM의 JSON 문자열 응답에서 `candidates` 배열 또는 `translation` 필드를 안전하게 파싱합니다.

#### 2.5 [`src/stages/s4_tts_sync.py`](src/stages/s4_tts_sync.py) — Stage 4: 2-Stage 음성 복제 합성 및 길이 비율 평가기
한국어 대사를 원화자 음색으로 합성(Stage 4-A)하고 성대 포먼트를 복원(Stage 4-B)한 뒤, 허용 발화 시간 대비 실제 음성 길이 비율($R$)을 측정합니다.
* **모듈 헬퍼 함수**:
  * **`_run_coro_sync(coro)`**: 일반 CLI 환경(`asyncio.run`)과 이미 이벤트 루프가 실행 중인 Jupyter/Colab 환경(별도 스레드 실행) 모두에서 비동기 코루틴을 충돌 없이 동기 실행합니다.
  * **`_estimate_speaker_f0_hz(wav_path) -> float`**: `librosa.yin`으로 참조 음성 화자의 기본 주파수(F0) 중앙값을 추정하여 신경망 폴백 보이스의 음역대/성별을 자동 매칭합니다.
* **`class _Stage4AGPTSoVITSAdapter`**: Stage 4-A 다계층 한국어 음성 합성 및 멀티 레퍼런스 스펙트럼 음색 적응 엔진입니다.
  * **`__init__(tts_cfg, work_dir)`**: 샘플링 하이퍼파라미터(`temperature=0.65`, `top_p=0.75`, `top_k=8`) 설정, 로컬 GPT-SoVITS API 서버 연결 확인, 로컬 어댑터 가중치 로드를 수행합니다.
  * **`_check_gpt_sovits_api() -> bool`**: 설정된 `api_url`(기본 `127.0.0.1:9880`) 소켓 연결 가능 여부를 검사합니다.
  * **`_configure_api_weights()`**: API 서버가 켜져 있고 파인튜닝 `.ckpt`/`.pth` 가중치가 존재할 경우 서버에 가중치 교체를 요청합니다.
  * **`_load_local_acoustic_adapter()`**: `speaker_timbre_adapter_fp16.pt`(또는 `.pth`)에서 주파수 대역별 포먼트 게인 곡선(`spectral_gain_curve`)을 GPU 텐서로 로드합니다.
  * **`_get_multi_ref_envelope(ref_paths)`**: Top-3 참조 음성들의 STFT 진폭 스펙트럼 평균 포락선(Multi-Ref Envelope)을 계산하고 캐싱합니다.
  * **`synthesize(...)`**: Tier 1(`GPT-SoVITS v2 API`) ➔ Tier 2(`edge-tts` 신경망 한국어 발음 + GPU 멀티 레퍼런스 스펙트럼 적응) ➔ Tier 3(오프라인 음절 포먼트 합성) 순으로 폴백하며 WAV 파일을 생성합니다(Ping-Pong 재시도 시 기존 파일을 덮어씀).
  * **`_synthesize_via_gpt_sovits_api(...) -> bool`**: GPT-SoVITS `/tts` 엔드포인트에 `ref_audio_path`와 `aux_ref_audio_paths`를 전송해 합성된 WAV를 저장합니다.
  * **`_synthesize_via_edge_tts_and_spectral_clone(...) -> bool`**: 원화자 F0에 맞춘 신경망 한국어 음성을 생성한 뒤 `_apply_multi_ref_spectral_adaptation()`으로 음색 포락선을 전이합니다.
  * **`_apply_multi_ref_spectral_adaptation(base_wav, ref_paths) -> np.ndarray`**: GPU `torch.stft`/`torch.istft` 연산으로 한국어 음성의 주파수 포락선을 원화자 멀티 레퍼런스 평균 스펙트럼 및 어댑터 게인 곡선에 맞춰 변환합니다.
  * **`_synthesize_offline_syllable_fallback(text, ref_wav_path, out_wav_path)`**: 네트워크와 API 서버가 모두 차단된 오프라인 테스트 환경에서 `count_korean_dubbing_syllables()` 음절 수에 비례하는 원화자 F0 배음 신호를 생성합니다.
  * **`unload()`**: 캐싱된 스펙트럼 텐서와 윈도우 버퍼를 정리합니다.
* **`class _Stage4BRVCTimbreRefiner`**: Stage 4-B 성대 음색·포먼트 복원 엔진입니다.
  * **`__init__(rvc_cfg)`**: `rvc_python` 패키지 및 `.pth` 모델이 존재하면 네이티브 RVC v2(`rmvpe`) 추론기를 로드하고, 없을 경우 GPU 코사인 특징 검색 포먼트 복원 모드를 준비합니다.
  * **`_get_speaker_feature_bank(ref_paths)`**: 멀티 레퍼런스 오디오에서 에너지 상위 유성음(Voiced) 프레임들의 STFT 스펙트럼 행렬(`index_bank`)과 L2 정규화 행렬을 구축합니다.
  * **`convert(in_wav_path, out_wav_path, model_path, index_path, multi_ref_paths)`**: 네이티브 RVC 추론을 수행하거나, 프레임별 코사인 유사도 Top-4 검색(`index_rate=0.75`)과 고주파 무성 자음 보호(`protect=0.33`), 이동 평균 포먼트 전이(`avg_pool1d`)를 거쳐 성대 음색이 복원된 WAV를 저장합니다.
  * **`unload()`**: GPU 특징 뱅크 캐시 및 추론 객체를 해제합니다.
* **`class VoiceClonerTTS`**: Stage 4 전체 배치 합성과 길이 평가를 조율하는 공개 클래스입니다.
  * **`__init__(config, work_dir)`**: 합성·RVC·동기화 임계값(`min_ratio=0.85`, `max_ratio=1.20`)을 초기화합니다.
  * **`synthesize_batch_and_evaluate(manifest, target_segments=None) -> List[DubbingSegment]`**: Stage 4-A 일괄 합성 및 즉시 언로드 ➔ Stage 4-B 일괄 음색 복원 및 즉시 언로드 ➔ 무음 트리밍 및 비율($R$) 측정을 수행하고, $R > 1.20$인 초과 세그먼트 큐를 반환합니다.
  * **`_run_rvc_v2_timbre_refinement_batch(manifest, segments_to_run, tts_dir)`**: `VRAMGuard` 보호 아래 `_Stage4BRVCTimbreRefiner`를 단독 로드하여 배치 변환 후 즉시 해제합니다.

#### 2.6 [`src/stages/s5_post_mix.py`](src/stages/s5_post_mix.py) — Stage 5: 타임 스트레칭 · 라우드니스 정규화 · BGM 더킹 마스터링
전 과정 CPU DSP로 동작하며 각 한국어 음성을 영상 타이밍에 정확히 맞추고 방송 표준 음압과 배경음 밸런스를 완성합니다.
* **`class AudioPostProcessorAndMixer`**:
  * **`__init__(config, work_dir)`**: 목표 라우드니스(`-16.0 LUFS`), 트루 피크 상한(`-1.5 dBTP`), 크로스페이드(`15ms`), 최대 배속 상한(`1.25x`) 설정을 로드합니다.
  * **`_smooth_asymmetric_envelope(raw_env, sr, attack_ms, release_ms) -> np.ndarray`**: 대사 시작 시에는 빠르게 감쇄(`attack_ms=120ms`)하고 대사 종료 후에는 부드럽게 복귀(`release_ms=400ms`)하도록 비대칭 커널 스무딩을 수행합니다.
  * **`_apply_peak_limiter(audio, ceiling_dbtp=-1.5) -> np.ndarray`**: 지정된 True-Peak 상한을 넘는 피크 구간에 부드러운 `tanh` 소프트 리미팅을 적용해 디지털 클리핑 왜곡을 원천 방지합니다.
  * **`run(manifest) -> DubbingManifest`**: ① 다음 세그먼트 시작 시각을 침범하지 않도록 슬롯 최대 허용 길이를 계산하여 `pyrubberband`(미설치 시 `librosa`)로 피치 유지 배속 보정 및 페이드 인/아웃을 적용하고, ② 전체 타임라인 보컬 캔버스를 `pyloudnorm`으로 `-16.0 LUFS` 정규화하며, ③ 대사 구간에서만 원본 BGM을 `-6dB` 감쇄(Sidechain Ducking)해 합성한 마스터 WAV(`final_mixed_master.wav`)를 생성합니다.

---

### 3. 유틸리티 모듈 (`src/utils/`)

#### 3.1 [`src/utils/vram_manager.py`](src/utils/vram_manager.py)
4GB VRAM 환경에서 복수 모델 동시 상주로 인한 OOM을 방지하는 GPU 메모리 생명주기 가드입니다.
* **`class VRAMGuard`**:
  * **`_ensure_baseline() -> float`**: 초기 CUDA 컨텍스트 드라이버 기본 점유량(MB)을 측정해 기준점으로 기록합니다.
  * **`get_vram_usage_mb() -> dict[str, float]`**: PyTorch 현재/피크 할당량(`allocated_mb`, `peak_allocated_mb`)뿐만 아니라 CTranslate2·`llama.cpp` 등 외부 C++ CUDA 엔진을 포함한 실제 하드웨어 활성 VRAM(`hw_active_mb`)과 여유 용량(`free_mb`)을 반환합니다.
  * **`log_vram(tag="")`**: 현재 활성/할당/피크/여유 VRAM 수치를 로그로 출력합니다.
  * **`clear_vram(tag="cleanup")`**: Python `gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.ipc_collect()`를 강제 실행합니다.
  * **`unload_model(*models, tag="model_unload")`**: 전달된 모델들의 `.close()`, `.unload()`, `.to("cpu")`를 안전하게 호출한 뒤 캐시를 정리합니다.
  * **`stage_context(stage_name, max_budget_mb=3400.0)`**: Stage 진입 전 피크 통계를 리셋·청소하고, 종료 시 피크 VRAM이 예산을 초과했는지 감시한 뒤 다시 VRAM을 비우는 컨텍스트 매니저입니다.

#### 3.2 [`src/utils/audio_metrics.py`](src/utils/audio_metrics.py)
CPU 전용 오디오 품질 분석 및 한국어 발화 음절 정밀 계산 유틸리티입니다.
* **`estimate_snr_db(audio, sr=16000) -> float`**: 클리핑 비율(`>= 0.99`) 검사 후 25ms 프레임 에너지의 75분위수(신호 전력)와 15분위수(배경 잡음 전력) 비율로 SNR(dB)을 추정합니다.
* **`trim_and_measure_wav(wav_path, top_db=32.0, pad_ms=40, write_back=True) -> Tuple[float, np.ndarray, int]`**: 앞뒤 무음을 `top_db` 기준으로 제거한 뒤 앞뒤 `40ms` 단일 안전 여백만 부여해 실제 발화 길이(초)를 반환합니다.
* **`_number_to_korean_syllable_count(num_str) -> int`**: 소수점 및 자릿수 수사를 반영하여 아라비아 숫자 문자열이 한국어로 발음될 때의 예상 음절 수(예: `2026` ➔ 5음절, `100` ➔ 1음절, `3.14` ➔ 4음절)를 산출합니다.
* **`count_korean_dubbing_syllables(text) -> int`**: 한글 음절(`[가-힣]`), `%` 기호(`퍼센트` 3음절), 숫자 수사 음절, 영문 대문자 약어 사전(`AI` 2음절, `LLM`/`GPU`/`API`/`TTS` 3음절 등) 및 일반 영단어 음절 근사치를 합산해 실제 성우/TTS 발화 음절 수를 반환합니다.
* **`count_pronounceable_units(text, lang="ko") -> int`**: `count_korean_dubbing_syllables()`를 호출하는 하위 호환 래퍼 함수입니다.

---

### 4. PS-TTS 조음 동기화 & Zero-VRAM 리랭커 패키지 (`pstts/`)

#### 4.1 [`pstts/phonetic_dtw.py`](pstts/phonetic_dtw.py)
외부 무거운 G2P나 GPU 모델 없이 순수 Python + NumPy만으로 영어 원문과 한국어 후보 문장의 입모양(모음 개구도·원순성) 흐름 유사도를 계산합니다.
* **`class VowelViseme` (`dataclass`)**: 모음 기호(`symbol`), 턱 벌림 개구도(`openness`, `0.0~1.0`), 입술 둥글림 원순성(`rounding`, `0.0~1.0`) 좌표를 담는 불변 데이터클래스입니다.
* **`extract_korean_vowels(text) -> List[VowelViseme]`**: 한국어 문장에서 영문 약어/숫자의 한국어 발음 모음 매핑과 한글 유니코드 자모 분해 공식(`((ord(ch) - 0xAC00) // 28) % 21`)을 이용해 발화 순서대로 2D 모음 시퀀스를 추출합니다.
* **`_rule_based_english_word_vowels(word) -> List[VowelViseme]`**: 핵심 어휘 발음 사전(`_EN_WORD_VOWEL_LEXICON`), 어말 무음 `e`(Silent-e) 제거, 이중모음 클러스터(`oo`, `ea`, `ou`, `ow`, `ai` 등) 규칙으로 영어 단어의 모음 시퀀스를 추출합니다.
* **`extract_english_vowels(text) -> List[VowelViseme]`**: 영어 문장 전체의 단어·숫자 토큰을 순회하며 영어 발화 모음 시퀀스를 생성합니다.
* **`vowel_euclidean_distance(v1, v2) -> float`**: 두 `VowelViseme` 간의 2차원 조음 유클리드 거리($\sqrt{\Delta O^2 + \Delta R^2}$)를 반환합니다.
* **`compute_vowel_dtw_similarity(en_text_or_vowels, ko_text_or_vowels) -> Tuple[float, float, List[Tuple[int, int]]]`**: 조음 유클리드 거리에 상대적 발화 시점 이탈(Temporal Drift) 페널티와 삽입/삭제 가중치를 결합한 DTW 비용 행렬을 계산하고, 경계 구간까지 완전 역추적하여 정규화된 입모양 유사도(`0.0 ~ 1.0`), 정규화 비용, 정렬 경로를 반환합니다.

#### 4.2 [`pstts/ps_comet_reranker.py`](pstts/ps_comet_reranker.py)
다중 번역 후보 중 길이·호흡·입모양·의미 보존이 가장 균형 잡힌 최적의 더빙 대사를 0MB VRAM(100% CPU)으로 선택합니다.
* **`class CandidateScore` (`dataclass`)**: 후보 ID, 한국어 대사, 실제/목표 음절 수, 세부 점수(`s_iso`, `s_ps`, `s_sem`), 가중 총점(`total_score`), 한글 모음 열, 호흡 위치 비율, 매칭된 전문용어 목록을 담는 평가 리포트입니다.
* **`class ZeroVRAMPSReranker`**:
  * **`__init__(mode="closeup_interview", alpha=None, beta=None, gamma=None, korean_sps=4.9)`**: 도메인 프리셋(`closeup_interview`: `0.40/0.35/0.25`, `lecture_slide`: `0.50/0.15/0.35`, `balanced`: `0.45/0.25/0.30`) 또는 사용자 지정 가중치를 설정합니다.
  * **`rerank(source_en, candidates_ko, allowed_duration_sec, target_syllables=None, source_pause_ratio=None, glossary=None) -> List[CandidateScore]`**: 각 후보의 $\alpha S_{\text{iso}} + \beta S_{\text{ps}} + \gamma S_{\text{sem}}$ 총점을 계산해 내림차순 정렬 리스트를 반환합니다(`results[0]`이 최종 채택 후보).
  * **`_score_isochrony_and_pause(ko_text, syl_count, target_syllables, src_pause_ratio)`**: 목표 음절 오차율(15% 초과 과장 문장에 가중 페널티 부여)과 문장 내부 호흡점 비율 일치도를 결합해 $S_{\text{iso}}$를 산출합니다.
  * **`_estimate_text_pause_ratio(text, is_korean=False) -> Optional[float]`**: 영문 복합어 하이픈(`self-attention` 등)을 제외하고 실제 문장 호흡 부호(`,`, `;`, `—`, ` - `)가 등장하는 상대적 발화 지점 비율을 추정합니다.
  * **`_build_consensus_vocabulary(candidates_ko) -> Dict[str, float]`**: MBR(Minimum Bayes Risk) 합의 원리를 응용해 후보군 간 공통으로 등장하는 2음절 어간의 상대 빈도를 구축합니다.
  * **`_score_semantic_preservation(source_en, ko_text, glossary, consensus_tokens)`**: 단어 경계 기반 전문용어 보존율(40%), 숫자 보존율(20%), 다중 후보 간 MBR 어간 합의도(25%), 강의 구어체 종결어미 자연스러움(15%)을 합산해 $S_{\text{sem}}$을 산출합니다.

#### 4.3 [`pstts/demo_prototype.py`](pstts/demo_prototype.py)
* **`run_demo()`**: 샘플 영어 딥러닝 강의 문장과 4가지 한국어 후보군에 대해 `ZeroVRAMPSReranker`와 `compute_vowel_dtw_similarity`를 실행하여 순위표, 모음 정렬 샘플을 출력하고 단위 검증(`assert`)을 수행합니다.

---

### 5. Google Colab 학습 및 E2E 데모 노트북 (`notebooks/`)

#### 5.1 [`notebooks/colab_t4_train_llm.ipynb`](notebooks/colab_t4_train_llm.ipynb)
TED 영-한 강연 데이터셋으로 `Qwen2.5-3B-Instruct`를 Stage 3의 2-Step JSON 포맷에 맞춰 QLoRA 파인튜닝하고 로컬 4GB 추론용 `Q4_K_M.gguf` 모델을 추출합니다.
* **`_make_colloquial_variants(ko_sent)`**: 참조 한국어 문장에서 구어체 종결어미 및 대명사 간결화 변형을 생성해 Step 2 다중 후보 JSON 학습 타깃을 구성합니다.
* **`class DynamicTokenBudgetBatchSampler`**: 시퀀스 토큰 길이순 버킷 정렬 후 배치 내 최대 토큰 예산(`max_tokens_per_batch=4096`)과 최대 문장 수(`16`) 안에서 배치 크기를 동적으로 조절하는 커스텀 PyTorch `Sampler`입니다.
* **`create_dynamic_cosine_lr_scheduler(...)`**: 선형 웜업(8%) 이후 최소 학습률 하한선(`min_lr_ratio=0.05`)까지 코사인 곡선으로 감쇠하는 `LambdaLR` 스케줄러를 생성합니다.
* **`class DynamicBatchSFTTrainer(SFTTrainer)`**: `get_train_dataloader()`와 `create_scheduler()`를 오버라이드하여 `DynamicTokenBudgetBatchSampler`와 코사인 스케줄러를 실제 학습 루프에 주입하며, `train_on_responses_only`와 결합해 Assistant JSON 응답 토큰에만 Loss를 부여합니다.

#### 5.2 [`notebooks/colab_t4_train_tts.ipynb`](notebooks/colab_t4_train_tts.ipynb)
원화자 음성(또는 `Bingsu/zeroth-korean`)에서 클린 데이터셋을 구축해 비파괴 스펙트럼 음색 어댑터를 학습하고 공식 프리트레인 GPT-SoVITS 가중치를 FP16으로 압축 패키징합니다.
* **`extract_english_speaker_dataset(input_media)`**: 업로드된 영어 강의 영상에서 FFmpeg + Demucs + Faster-Whisper로 3~9.5초 클린 발화 슬라이스와 전사 리스트를 자동 추출합니다.
* **`prepare_verified_zeroth_korean_speaker(target_num_clips=120)`**: 원본 영상 미업로드 시 `Bingsu/zeroth-korean` 스트리밍 데이터셋에서 단일 화자 클린 음성 클립을 구축합니다.
* **`class DynamicAudioBucketBatchSampler`**: 오디오 재생 길이(초) 버킷 정렬을 통해 배치당 총 오디오 시간 합계(`max_batch_duration_sec=48.0초`) 이내로 배치 크기를 동적 구성합니다.
* **`build_tts_cosine_lr_scheduler(...)`**: 10% 선형 웜업 및 코사인 감쇠 스케줄러를 생성합니다.
* **`class SpeakerMelDataset`**: 24kHz 리샘플링 및 192차원 로그 멜 스펙트로그램 평균 화자 임베딩 벡터를 추출하는 데이터셋입니다.
* **`class ResidualSpectralAdapter(nn.Module)`**: 공식 프리트레인 SoVITS 가중치를 훼손하지 않고 화자의 STFT 주파수 대역별 포먼트 게인 곡선(`513 bins`)과 음색 프로토타입을 학습해 `speaker_timbre_adapter_fp16.pt`로 내보내는 경량 신경망 어댑터입니다.
* **`export_and_compress_checkpoint_to_fp16(src_ckpt_path, dst_path)`**: 체크포인트에서 옵티마이저 상태를 제거하고 부동소수점 가중치를 FP16으로 변환·검증 후 ZIP 아카이브로 묶습니다.

#### 5.3 [`notebooks/colab_e2e_interactive_demo.ipynb`](notebooks/colab_e2e_interactive_demo.ipynb)
Colab T4 GPU에서 샘플 영상 생성부터 Stage 0~5 전 과정을 실행하며 단계별 오디오/비디오 플레이어와 하드웨어 VRAM 수치를 실시간 출력하는 인터랙티브 노트북입니다.
* **`log_vram(stage_tag, clear_cache=False)`**: PyTorch 할당 메모리와 `torch.cuda.mem_get_info` 기반 실제 하드웨어 GPU 점유량을 함께 출력합니다.
* **`find_weight_file(pattern)`**: `/content/models/` 및 Google Drive 백업 경로에서 업로드된 `.gguf`, `.pth`, `.ckpt`, `.pt`, `.index` 가중치를 자동 탐색합니다.
* **`_create_sample_english_lecture_video(out_mp4)`**: 영어 강의 음성과 스테레오 BGM 화음을 합성해 테스트용 `.mp4` 강의 영상을 자동 생성합니다.
* **`check_llama_cpp_cuda_available()` / `translate_all_segments_2step_gpu(...)` / `parse_llm_ko_output(...)` / `build_sliding_window_context(...)`**: `llama-cpp-python` CUDA 오프로딩 지원 여부를 점검하고(미지원 시 Transformers 4-bit NF4 + LoRA GPU 모드로 자동 전환), 2-Step 슬라이딩 윈도우 번역 및 `ZeroVRAMPSReranker` 평가를 수행합니다.
* **`class MultiRefGPTSoVITSStage4AGPU` & `class RVCv2TimbreRefinerStage4BGPU`**: 노트북 단독 실행 환경에서 Top-3 멀티 레퍼런스 스펙트럼 평균화(`Stage 4-A`)와 유성음 특징 검색 포먼트 복원(`Stage 4-B`)을 GPU 텐서로 수행하고 즉시 VRAM을 해제합니다.

---

## 🚀 실행 방법 (How to Run)

### 방법 A. Google Colab T4 인터랙티브 실행
1. Google Colab(`런타임` ➔ `런타임 유형 변경` ➔ `T4 GPU`)에 [`notebooks/colab_e2e_interactive_demo.ipynb`](notebooks/colab_e2e_interactive_demo.ipynb)를 업로드합니다.
2. [`notebooks/colab_t4_train_llm.ipynb`](notebooks/colab_t4_train_llm.ipynb) 및 [`notebooks/colab_t4_train_tts.ipynb`](notebooks/colab_t4_train_tts.ipynb)에서 생성한 가중치를 `/content/models/`에 배치한 뒤 셀을 순서대로 실행합니다.

### 방법 B. 로컬 4GB VRAM PC CLI 실행 (`main.py`)
```powershell
winget install Gyan.FFmpeg
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install --force-reinstall llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

python main.py `
  --input workspace/input/english_lecture.mp4 `
  --output workspace/output/korean_dubbed.mp4 `
  --source-lang en `
  --target-lang ko `
  --config configs/inference_4gb_vram.yaml

python -m pstts.demo_prototype
```

---

## 📚 관련 기술 문서
* [`pstts/PSTTS_FUTURE_ROADMAP.md`](pstts/PSTTS_FUTURE_ROADMAP.md): 영-한 2D 조음 공간 DTW 입모양 정렬 및 `ZeroVRAMPSReranker` 수식·설계 명세서
