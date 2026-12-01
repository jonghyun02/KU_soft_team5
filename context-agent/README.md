# Context Agent (전사 + 입술 판정 + 보컬 → 더빙 컨텍스트)

파이프라인에서 **WhisperX / InsightFace / Mel-Band RoFormer** 결과 세 가지를 합쳐
**Dubbing-aware MT**가 바로 쓸 수 있는 유닛별 JSON을 만듭니다. 의존성은 `numpy` 하나입니다(`soundfile`은 있으면 사용).

```bash
python -m context_agent --transcript whisperx.json --face face.json --vocals vocals.wav -o context.json
```

```python
from context_agent import ContextAgent, build_mt_prompt, check_fit
ctx = ContextAgent(llm=my_llm).run("whisperx.json", face="face.json", vocals="vocals.wav")
for u in ctx["units"]:
    ko = my_llm(build_mt_prompt(u, ctx["global"]))
    fit = check_fit(u, ko)          # too_long / too_short 면 advice 붙여 재번역
```

## 알고리즘

| 단계 | 입력 | 하는 일 |
|---|---|---|
| 1. 전사 정리 | WhisperX JSON | 단어 평탄화, 타임스탬프 누락 단어(숫자 등) 보간, 겹침 정리 |
| 2. 쉼 탐지 | 단어 gap + 보컬 VAD | gap ≥ 0.25s 를 후보로 잡고 VAD로 검증. WhisperX가 단어 끝을 무음까지 늘려 gap이 안 보이는 쉼도 VAD로 복구 |
| 3. 유닛 분할 | 단어 + 쉼 | 문장 끝/긴 쉼(≥0.6s)에서 1차 분할 → 8초 초과면 (쉼 > 쉼표 > 접속사, 균형) 점수로 재귀 분할 → 1.2초 미만은 쉼이 짧은 쪽 이웃과 병합 |
| 4. 입술 모드 | InsightFace | 프레임별 가장 큰 얼굴 → det_score, 얼굴 크기, 입꼬리 kps, yaw/pitch로 `full / partial / off` 판정 → 0.5초 다수결 스무딩 → 유닛별 비율(full ≥70% → full, 보임 ≥30% → partial, 그 외 off) |
| 5. 길이 예산 | 3 + 4 | 쉼을 뺀 순수 발화 시간 × 한국어 목표 속도(기본 6.5음절/초를 화자 속도로 보정, 5.0~8.5 범위) = 목표 음절 수. 허용 오차는 입술 모드별로 full ±5%, partial ±15%, off ±30% |
| 6. 컨텍스트 | 전체 | 앞뒤 유닛 문장, 용어 후보(문장 중간 대문자·약어·숫자), 말투. LLM을 연결하면 요약·톤·용어 번역도 채움 |

유닛 안에 쉼이 있으면 `chunks`로 나뉘고, MT 프롬프트가 번역문에도 같은 위치에 ` / `를 넣도록 요구합니다. 그러면 TTS가 원본과 같은 곳에서 쉬게 됩니다.

## 입력 형식
- **face.json**: InsightFace 프레임 단위 `{"fps","width","height","frames":[{"t","faces":[{"bbox","det_score","kps","pose"}]}]}`
  또는 이미 판정된 구간 `{"intervals":[{"start","end","mode"}]}`
- **vocals.wav**: 보컬 stem(16/32bit PCM WAV)

## 출력 (유닛 하나)
`id, start, end, duration, net_speech, source_text, sentence_complete, words[], src_syllables, src_rate_sps,
pause_before/after, internal_pauses[], chunks[], face{mode, ratios}, lipsync{apply, priority},
timing{ko_rate_sps, tolerance, target_syllables{min,ideal,max}, target_duration, duration_range},
low_confidence_words[], context{prev,next}`
그리고 최상위에 립싱크 단계용 `face_timeline` 구간 리스트가 있습니다.

## 튜닝 포인트 (`AgentConfig`)
- `ko_base_rate`: 사용하는 한국어 TTS의 실제 발화 속도로 맞추세요(TTS로 몇 문장 합성해서 음절/초를 재면 됩니다).
- `min_unit` / `max_unit`: MuseTalk/LatentSync 처리 단위와 맞추면 좋습니다.
- `tolerance`: 립싱크 품질을 보고 조정하세요.
