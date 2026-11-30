# 🚀 PS-TTS 논문 기반 차세대 고도화 기획서 (`Zero-VRAM PS-Reranker` 아키텍처)

> **기준 논문:** Hong, Song 외 (GIST · AunionAI), *"PS-TTS: Phonetic Synchronization in Text-to-Speech for Achieving Natural Automated Dubbing"*, arXiv:2604.09111 v4  
> **기획 목표:** 기존 프로젝트(`jang1`)의 **4GB VRAM 로컬 추론 제약(Peak ≤ 2.65GB)**을 1MB도 초과하지 않으면서, **100% CPU 연산만으로 `PS-TTS` 및 `PS-Comet`의 핵심 메커니즘(모음 DTW 입모양 동기화 + 문장 내 호흡 일치 + 의미 보존 다중 후보 리랭킹)을 통합**하는 고도화 설계안.

---

## 1. 배경 및 문제 정의 (Why PS-TTS Integration?)

현재 우리의 기본 파이프라인(`v2.1`)은 문장의 **전체 시작 시점(`start_sec`)과 종료 시점(`end_sec`)의 길이(Isochrony)**를 맞추는 데에는 최적화되어 있으나, GIST·AunionAI의 **PS-TTS 논문**과 비교했을 때 다음 3가지 한계가 존재합니다.

1. **시각적 입모양(Vowel Lip-Sync) 불일치:**
   * 강사나 인터뷰이가 화면에 클로즈업될 때, 영어 원문에서 입을 크게 벌리는 모음(`/a/`, `/o/`) 구간에 한국어 더빙에서는 입을 다무는 모음(`ㅡ`, `ㅣ`)이 배치되면 영상 변형 없는 더빙에서 시각적 이질감이 발생합니다.
2. **문장 내부 호흡(Intra-sentence Pause) 미반영:**
   * 8~10초짜리 긴 문장 안에서 원화자가 쉼표(`,`)나 강조를 위해 0.3~0.5초간 숨을 고르는 지점과 한국어 번역문의 호흡 지점이 어긋날 수 있습니다.
3. **단일 번역 생성(Greedy Decoding)으로 인한 축약 의미 손실 위험:**
   * 1개의 번역문만 생성한 뒤 길이가 넘치면 재번역(Ping-Pong)을 요청하므로, 애초에 **"길이도 맞고 + 입모양(모음)도 비슷하고 + 원문 의미도 가장 잘 보존된"** 최적의 문장을 한 번에 고르지 못합니다.

### 💡 해결 전략: `Zero-VRAM Multi-Candidate PS-Reranker` (100% CPU 구동)
PS-TTS 논문의 원형 아키텍처는 무거운 신경망 평가 모델(`COMET`, ~2GB VRAM)을 추가로 띄워야 하지만, 우리는 **4GB VRAM 제약**을 지켜야 합니다. 따라서:
* **GPU (`Qwen2.5-3B`):** 한 세그먼트당 단일 문장 대신 **$K=3 \sim 5$개의 서로 다른 구어체 패러프레이징 후보 리스트**를 한 번의 추론으로 생성합니다 (추가 VRAM 소모 `0 MB`).
* **CPU (`Zero-VRAM PS-Reranker`):** GPU에서 LLM이 내려간 뒤, **100% CPU에서 동작하는 ① 한-영 모음 개구도(Vowel Aperture) DTW 거리 계산기, ② 문장 내 쉼표/호흡 위치 정렬기, ③ 경량 의미 보존 스코어러(Glossary & ONNX/TF-IDF Cosine)**를 결합해 $K$개 후보 중 최고점 문장 1개를 선정하여 TTS로 넘깁니다.

---

## 2. 고도화 아키텍처 흐름도 (PS-TTS 통합 파이프라인)

```mermaid
flowchart TB
    subgraph STAGE2_EXT["Stage 2 확장: 음운·호흡 타임라인 추출 (Phonetic & Pause Extraction)"]
        STT["Faster-Whisper INT8<br/>(Word-level Timestamps)"] --> PAUSE["문장 내 호흡점(Sub-pause) 감지<br/>(단어 간 공백 ≥ 0.25초 지점 추출)"]
        STT --> EN_G2P["영어 G2P 음소/모음 시퀀스 변환 (CPU)<br/>(CMUdict / g2p_en → ARPAbet 모음 추출)"]
        PAUSE & EN_G2P --> SRC_PROFILE["원본 발화 프로파일 생성<br/>• 전체 허용 시간 (T_allow)<br/>• 내부 휴지 비율 위치 (Pause Ratio)<br/>• 시간축 모음 개구도 시퀀스 V_en(t)"]
    end

    subgraph STAGE3_EXT["Stage 3 확장: K-후보 패러프레이징 생성 (Multi-Candidate Paraphrasing)"]
        SRC_PROFILE --> LLM["Qwen2.5-3B-EN2KO (GGUF Q4_K_M)<br/>[Peak VRAM: ~2.35GB]"]
        LLM -->|"단일 프롬프트로 K=3~5개<br/>다양한 어순/어휘 후보 동시 생성"| CANDS["한국어 더빙 후보군 (Candidates 1..K)<br/>Cand 1: '오늘은 트랜스포머 원리를 알아봅니다.'<br/>Cand 2: '이번엔 트랜스포머 구조를 살펴볼게요.'<br/>Cand 3: '트랜스포머가 어떻게 작동하는지 보죠.'"]
    end

    subgraph PS_RERANKER["🔥 신규 모듈: Zero-VRAM PS-Comet Reranker (100% CPU 연산 | VRAM 0MB)"]
        CANDS --> SCORE_ISO["① 등시성 & 내부 호흡 점수 (S_iso)<br/>• 목표 음절 수(N_target) 오차율<br/>• 쉼표(,) 위치와 원본 Sub-pause 일치도"]
        CANDS --> SCORE_PS["② 모음 DTW 입모양 동기화 점수 (S_ps)<br/>• 한글 자모 분해 → 중성(모음) 시퀀스 V_ko 추출<br/>• 영어 모음 V_en 과 한국어 모음 V_ko 간<br/>  조음 개구도(입 벌림/원순성) DTW 최소 거리 산출"]
        CANDS --> SCORE_SEM["③ 경량 의미 보존 점수 (S_sem)<br/>• 필수 전문용어(Glossary) 포함률<br/>• CPU Multilingual Embedding 코사인 유사도"]

        SCORE_ISO & SCORE_PS & SCORE_SEM --> TOTAL["최종 결합 스코어링 (Joint Optimization)<br/>Score(k) = α·S_iso(k) + β·S_ps(k) + γ·S_sem(k)"]
        TOTAL -->|"최고점 후보 1개 채택 (Best Candidate)"| BEST_KO["최적 한국어 더빙 대사 확정"]
    end

    subgraph STAGE4_EXT["Stage 4 & 5: 구절 단위 동기화 TTS 및 마스터링"]
        BEST_KO --> TTS["GPT-SoVITS v2 (FP16)<br/>[Peak VRAM: ~2.60GB]"]
        TTS --> SUB_SYNC["구절(Sub-phrase) 단위 정밀 타임 스트레칭<br/>(pyrubberband로 문장 내부 호흡점까지 1:1 정렬)"]
    end
```

---

## 3. PS-TTS 핵심 개념의 EN ➔ KO 경량화 구현 명세

### 3.1 [Phonetic Sync] 영-한 교차 언어 모음(Vowel) 거리 행렬 및 DTW 정렬

PS-TTS 논문의 핵심은 **"자음보다 모음(Vowel)이 발화 지속 시간이 길고 시각적 입모양(Viseme)을 결정한다"**는 점에 착안하여, 원어 모음 시퀀스와 번역어 모음 시퀀스를 **DTW(Dynamic Time Warping)**로 정렬하는 것입니다.

이를 4GB VRAM 환경(CPU 0MB VRAM)에 맞게 다음과 같이 수치화합니다.

#### ① 영-한 모음 조음/시각적 특징 공간 (2D Vowel Viseme Space)
모든 영어 모음(ARPAbet)과 한국어 중성(모음 21종)을 **입을 벌리는 크기(Jaw Openness, $O \in [0, 1]$)**와 **입술을 둥글게 모으는 정도(Lip Rounding, $R \in [0, 1]$)**의 2차원 좌표로 매핑합니다.

| 시각적 입모양 분류 | 영어 모음 (ARPAbet) | 한국어 대응 중성 (모음) | 개구도 ($O$: 입 벌림) | 원순성 ($R$: 입술 둥글림) |
| :--- | :--- | :--- | :---: | :---: |
| **대개구 비원순 (아/애)** | `AA`, `AE`, `AH`, `AY`, `AW` | `ㅏ`, `ㅐ`, `ㅑ`, `ㅒ`, `ㅘ` | `0.85 ~ 1.00` | `0.10 ~ 0.25` |
| **중개구 평순 (어/에)** | `EH`, `ER`, `EY` | `ㅓ`, `ㅔ`, `ㅕ`, `ㅖ` | `0.50 ~ 0.70` | `0.15 ~ 0.30` |
| **중·소개구 원순 (오/우)** | `AO`, `OW`, `OY`, `UH`, `UW` | `ㅗ`, `ㅛ`, `ㅜ`, `ㅠ`, `ㅝ`, `ㅚ`, `ㅟ` | `0.30 ~ 0.60` | `0.80 ~ 1.00` |
| **폐모음 평순 (이/으)** | `IH`, `IY` | `ㅣ`, `ㅡ`, `ㅢ` | `0.10 ~ 0.25` | `0.00 ~ 0.10` |

#### ② 모음 시퀀스 간 DTW(Dynamic Time Warping) 비용 산출
1. 영어 원문 문장에서 `g2p_en`(CPU 사전 기반, 1ms 소요)으로 영어 모음 시퀀스 $V_{\text{en}} = [v_1^{\text{en}}, v_2^{\text{en}}, \dots, v_N^{\text{en}}]$을 추출합니다.
2. 한국어 번역 후보 문장 $k$에서 유니코드 한글 자모 분해 공식(`중성 인덱스 = ((초성·중성·종성 코드 - 0xAC00) // 28) % 21`)으로 한국어 모음 시퀀스 $V_{\text{ko}}^{(k)} = [v_1^{\text{ko}}, v_2^{\text{ko}}, \dots, v_M^{\text{ko}}]$을 추출합니다.
3. 두 모음 간 국소 거리(Local Cost)를 유클리드 거리 $d(v_i^{\text{en}}, v_j^{\text{ko}}) = \sqrt{(O_i - O_j)^2 + (R_i - R_j)^2}$로 정의하고, 표준 DTW 알고리즘으로 정규화된 정렬 비용 $\text{DTW}(V_{\text{en}}, V_{\text{ko}}^{(k)})$를 계산합니다:
   $$S_{\text{ps}}(k) = 1.0 - \frac{\text{DTW}\left(V_{\text{en}}, V_{\text{ko}}^{(k)}\right)}{\max(N, M)}$$
   * **$S_{\text{ps}}(k)$가 1.0에 가까울수록:** 원본 영어 영상에서 강사가 입을 크게 벌리거나(`ㅏ`) 오므리는(`ㅗ/ㅜ`) 타이밍 흐름과 한국어 더빙 대사의 모음 흐름이 시각적·음운적으로 완벽히 일치함을 의미합니다.

---

### 3.2 [Intra-Sentence Isochrony] 문장 내부 호흡점(Sub-pause) 동기화

문장 전체 길이만 맞추는 것을 넘어, 문장 중간의 호흡(Pause)까지 맞추는 고도화 기법입니다.

* **원본 호흡 비율 추출:** Stage 2(`Faster-Whisper`)의 단어 단위 타임스탬프에서 단어와 단어 사이 간격이 `0.25초 ~ 0.70초`인 **내부 호흡점(Intra-sentence Pause)**을 찾습니다.
  * 예: 6.0초 문장 중 2.4초 지점에 0.4초 호흡이 있다면 $\rightarrow$ **호흡 위치 비율 $p_{\text{src}} = 2.4 / 6.0 = 0.40$ (40% 지점)**
* **번역문 구절 호흡 매칭:** LLM에게 번역 후보를 생성할 때 원본의 호흡 위치 비율($40\%$ 지점)에 쉼표(`,`)가 오도록 유도하고, 후보 문장 $k$에서 쉼표 앞까지의 음절 수 비율 $p_{\text{ko}}^{(k)}$를 계산하여 평가합니다:
  $$S_{\text{iso}}(k) = \underbrace{\left(1 - \frac{|N_{\text{ko}}^{(k)} - N_{\text{target}}|}{N_{\text{target}}}\right)}_{\text{전체 음절 수 일치도}} \times 0.7 + \underbrace{\left(1 - |p_{\text{src}} - p_{\text{ko}}^{(k)}|\right)}_{\text{내부 쉼표/호흡 위치 일치도}} \times 0.3$$

---

### 3.3 [PS-Comet 경량화] Zero-VRAM 의미 보존 스코어러 ($S_{\text{sem}}$)

PS-TTS 논문의 `PS-Comet`은 음운(모음)을 맞추려다 번역의 원래 의미가 훼손되는 것을 막기 위해 `COMET` 모델을 사용합니다. 이를 4GB VRAM 환경에서 **VRAM 소모 0MB**로 구현하는 2단계 설계입니다.

1. **Tier 1 (초경량 규칙 & 용어집 검증 — CPU 0MB):**
   * 전역 컨텍스트의 필수 전문용어(`glossary`)와 숫자 데이터가 후보 문장 $k$에 누락 없이 모두 포함되었는지 검사합니다 (누락 시 페널티 부여).
2. **Tier 2 (CPU ONNX 다국어 문장 임베딩 유사도 — CPU RAM ~150MB, VRAM 0MB):**
   * 무거운 GPU COMET 대신, `onnxruntime` CPU 모드로 구동되는 초경량 다국어 문장 임베딩 모델(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` INT8 ONNX, ~110MB)을 사용하여 영어 원문 $E$와 한국어 후보 $K_k$ 간의 코사인 의미 유사도를 5ms 내에 산출합니다:
     $$S_{\text{sem}}(k) = \cos\left(\text{Emb}_{\text{CPU}}(E),\ \text{Emb}_{\text{CPU}}(K_k)\right)$$

---

### 3.4 최종 PS-Comet 결합 목적 함수 (Joint Scoring Formula)

$K$개의 후보 번역문($k \in \{1, \dots, K\}$) 중 최종 채택할 최적의 더빙 대사 $k^*$는 다음 가중치 합을 최대화하는 문장으로 선정됩니다:

$$k^* = \arg\max_{k \in \{1..K\}} \left[ \alpha \cdot S_{\text{iso}}(k) + \beta \cdot S_{\text{ps}}(k) + \gamma \cdot S_{\text{sem}}(k) \right]$$

* **도메인별 추천 가중치 프리셋 (`configs/` 설정 연동 구상):**
  * **프리셋 1 — 슬라이드/화면 중심 강의 영상 (기본):** $\alpha = 0.50\ (\text{길이/호흡}),\ \beta = 0.15\ (\text{모음 입모양}),\ \gamma = 0.35\ (\text{의미 정확도})$
  * **프리셋 2 — 강사/인터뷰이 얼굴 클로즈업 영상 (PS-TTS 모드):** $\alpha = 0.40\ (\text{길이/호흡}),\ \beta = 0.35\ (\text{모음 입모양}),\ \gamma = 0.25\ (\text{의미 정확도})$

---

## 4. 기존 파이프라인(`src/`) 대비 기대 효과 및 도입 로드맵

### 4.1 기대 효과 비교

| 평가 항목 | 현재 파이프라인 (`v2.1`) | **`PS-TTS` 통합 고도화안 (`v3.0 Future`)** | 개선 효과 |
| :--- | :--- | :--- | :--- |
| **1차 TTS 길이 통과율** | 약 `85 ~ 90%` (나머지 10~15%는 Ping-Pong 재번역) | **약 `96 ~ 99%`** ($K=3$개 중 가장 길이가 잘 맞는 후보를 사전 선별) | Ping-Pong 모델 재로드 횟수를 사실상 **0회**로 단축 |
| **시각적 립싱크 (모음 일치도)** | 고려하지 않음 (무작위) | **한-영 모음 개구도/원순성 DTW 최소 거리 후보 채택** | 인물 클로즈업 인터뷰에서 입모양 이질감 대폭 감소 |
| **문장 내 쉼(Pause) 자연스러움** | 문장 시작/끝만 일치 | **쉼표(`,`) 기준 구절(Sub-phrase) 단위 호흡 분할 매칭** | 긴 문장에서도 원화자의 제스처·호흡과 한국어 대사가 일치 |
| **추가 GPU VRAM 요구량** | Peak `≤ 2.65 GB` | **Peak `≤ 2.65 GB` (추가 VRAM `0 MB`)** | 4GB VRAM 로컬 추론 조건 100% 그대로 유지 |

---

### 4.2 단계별 구현 로드맵 (Implementation Phases)

향후 코드 고도화 시 기존 구조를 깨지 않고 아래 3개 모듈만 플러그인 형태로 추가하면 됩니다:

1. **Phase 1 — 한글/영어 모음 추출 및 DTW 계산기 구현 (`pstts/phonetic_dtw.py` 예정):**
   * 순수 Python 유니코드 연산 기반 한글 중성(모음) 분리기 + `g2p_en` 영어 모음 추출기 + 2D 조음 거리(개구도/원순성) DTW 알고리즘 구현 (외부 무거운 패키지 불필요)
2. **Phase 2 — LLM 다중 후보 생성 프롬프트 확장 (`s3_translator.py` 연동):**
   * `Qwen2.5-3B`가 `{"candidates": ["후보1", "후보2", "후보3"]}` 형태로 어휘와 어순을 조금씩 달리한 3개의 한국어 구어체 후보를 한 번에 출력하도록 프롬프트 및 Colab T4 학습 데이터셋 확장
3. **Phase 3 — `Zero-VRAM PS-Reranker` 및 구절 분할 타임 스트레칭 연동:**
   * $S_{\text{iso}} + S_{\text{ps}} + S_{\text{sem}}$ 결합 스코어러로 최적 후보를 선정하고, 문장 내 쉼표(`,`)와 원본 호흡점(Sub-pause)을 기준으로 오디오를 2개 구절로 나누어 `pyrubberband`를 적용하는 Sub-phrase Sync 도입

---

## 5. 참고 문헌 (References)
* Hong, Song, et al. (GIST & AunionAI), *"PS-TTS: Phonetic Synchronization in Text-to-Speech for Achieving Natural Automated Dubbing"*, arXiv preprint **arXiv:2604.09111v4**.
* Rei, Stewart, et al., *"COMET: A Neural Framework for MT Evaluation"*, EMNLP 2020.
