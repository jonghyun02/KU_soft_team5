import json
import wave

import numpy as np
import pytest

from context_agent import AgentConfig, ContextAgent, build_mt_prompt, check_fit, ko_syllables
from context_agent.timing import en_syllables

SR = 16000


def make_words(script):
    """script: [(word, dur, gap_after)] → WhisperX 형식 단어 + 실제 발화 구간."""
    t, out, speech = 0.5, [], []
    for w, d, g in script:
        out.append({"word": w, "start": round(t, 3), "end": round(t + d, 3), "score": 0.9})
        speech.append((t, t + d))
        t += d + g
    return out, speech, t


SCRIPT = (
    [("Hello", .35, .05), ("everyone.", .5, .7)] +
    # 긴 문장(>8s): 중간 쉼표+쉼에서 분할돼야 함
    [(w, .32, .06) for w in "Today I want to talk about how we learn languages,".split()] +
    [("", 0, 0)] * 0 +
    [("and", .2, .05)] +
    [(w, .32, .06) for w in "why the brain treats a second language very differently from the first one we hear as children.".split()] +
    [("In", .15, .05), ("1990", .6, .05), ("researchers", .55, .05), ("at", .1, .05),
     ("MIT", .4, .05), ("found", .3, .05), ("something", .4, .05), ("surprising.", .7, .3)]
)


@pytest.fixture
def data(tmp_path):
    words, speech, total = make_words(SCRIPT)
    # "languages," 뒤에 0.5초 쉼 삽입(전체 시간 이동)
    k = next(i for i, w in enumerate(words) if w["word"] == "languages,")
    for w in words[k + 1:]:
        w["start"] += 0.5; w["end"] += 0.5
    speech = [(s, e) if i <= k else (s + .5, e + .5) for i, (s, e) in enumerate(speech)]
    total += 0.5

    # VAD 전용 쉼: "brain" 뒤 0.4초 무음인데 WhisperX 가 brain 의 end 를 늘려 gap 이 안 보이게
    b = next(i for i, w in enumerate(words) if w["word"] == "brain")
    for w in words[b + 1:]:
        w["start"] += 0.4; w["end"] += 0.4
    speech = [(s, e) if i <= b else (s + .4, e + .4) for i, (s, e) in enumerate(speech)]
    words[b]["end"] = words[b + 1]["start"]  # 정렬 오차 재현
    total += 0.4

    # 숫자 타임스탬프 누락(WhisperX 흔한 증상)
    y = next(i for i, w in enumerate(words) if w["word"] == "1990")
    del words[y]["start"], words[y]["end"]

    tr = {"language": "en", "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "words": words}]}
    tp = tmp_path / "wx.json"; tp.write_text(json.dumps(tr))

    # 보컬 stem: 발화 구간에 톤 + 약한 노이즈
    n = int((total + 1) * SR)
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.002, n)
    for s, e in speech:
        a, z = int(s * SR), int(e * SR)
        x[a:z] += 0.3 * np.sin(2 * np.pi * 180 * np.arange(z - a) / SR)
    vp = tmp_path / "vocals.wav"
    with wave.open(str(vp), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    # InsightFace 프레임: 0~9s 정면, 9~14s 옆얼굴(yaw 45), 이후 얼굴 없음
    frames, fps = [], 25
    for f in range(int((total + 1) * fps)):
        t = f / fps
        if t < 9:
            faces = [{"bbox": [800, 200, 1100, 600], "det_score": .95,
                      "kps": [[890, 330], [1010, 330], [950, 400], [900, 480], [1000, 480]], "pose": [0, 5, 0]}]
        elif t < 14:
            faces = [{"bbox": [800, 200, 1100, 600], "det_score": .9,
                      "kps": [[890, 330], [1010, 330], [1000, 400], [930, 480], [1010, 480]], "pose": [0, 45, 0]}]
        else:
            faces = []
        frames.append({"t": t, "faces": faces})
    fp = tmp_path / "face.json"
    fp.write_text(json.dumps({"fps": fps, "width": 1920, "height": 1080, "frames": frames}))
    return tp, fp, vp


def test_full_pipeline(data):
    tp, fp, vp = data
    ctx = ContextAgent().run(tp, face=fp, vocals=vp)
    units = ctx["units"]
    cfg = AgentConfig()

    # 모든 단어가 정확히 한 번씩, 순서대로
    all_w = [w["w"] for u in units for w in u["words"]]
    assert all_w == [w for w, *_ in SCRIPT]

    # 유닛 길이 제약
    for u in units:
        assert u["duration"] <= cfg.max_unit + 1e-6
    # 긴 문장은 쉼표+쉼 지점에서 분할
    assert any(u["source_text"].endswith("languages,") for u in units)

    # 누락된 1990 보간됨 + 저신뢰 표시
    u1990 = next(u for u in units if "1990" in u["source_text"])
    w = next(w for w in u1990["words"] if w["w"] == "1990")
    assert w.get("interp") and "1990" in u1990["low_confidence_words"]

    # VAD 가 gap 없는 쉼을 복구
    ub = next(u for u in units if "brain" in u["source_text"])
    assert any(p["source"] == "vad" and p["dur"] >= 0.3 for p in ub["internal_pauses"])
    assert len(ub["chunks"]) == len(ub["internal_pauses"]) + 1

    # 입술 모드: 첫 유닛 full, 마지막(얼굴 없음) off
    assert units[0]["face"]["mode"] == "full" and units[0]["lipsync"]["priority"] == "strict"
    assert units[-1]["face"]["mode"] == "off" and not units[-1]["lipsync"]["apply"]
    assert {iv["mode"] for iv in ctx["face_timeline"]} == {"full", "partial", "off"}

    # 예산: full 은 좁고 off 는 넓음
    tf = units[0]["timing"]; to = units[-1]["timing"]
    assert tf["tolerance"] < to["tolerance"]
    ts = tf["target_syllables"]
    assert ts["min"] <= ts["ideal"] <= ts["max"]

    # 용어 후보
    terms = {g["term"] for g in ctx["global"]["glossary"]}
    assert "MIT" in terms and "1990" in terms

    # 문맥 연결
    assert units[1]["context"]["prev"] == [units[0]["source_text"]]


def test_without_optional_inputs(data):
    tp, _, _ = data
    ctx = ContextAgent().run(tp)
    assert all(u["face"]["mode"] == "unknown" for u in ctx["units"])
    assert ctx["inputs"] == {"transcript": True, "face": False, "vocals_vad": False}


def test_face_intervals_input(data):
    tp, _, _ = data
    face = {"intervals": [{"start": 0, "end": 30, "mode": "patial"}]}  # 오타 허용
    ctx = ContextAgent().run(tp, face=face)
    assert ctx["units"][0]["face"]["mode"] == "partial"


def test_mt_prompt_and_fit(data):
    tp, fp, vp = data
    ctx = ContextAgent(llm=lambda p: '{"summary":"언어 학습 강연","glossary_ko":{"MIT":"MIT"}}').run(tp, fp, vp)
    assert ctx["global"]["summary"] == "언어 학습 강연"
    u = next(u for u in ctx["units"] if len(u["chunks"]) > 1)
    p = build_mt_prompt(u, ctx["global"])
    assert "' / '" in p and str(u["timing"]["target_syllables"]["ideal"]) in p

    ideal = u["timing"]["target_syllables"]["ideal"]
    assert check_fit(u, "가" * ideal)["verdict"] == "ok"
    assert check_fit(u, "가" * (ideal * 2))["verdict"] == "too_long"
    assert check_fit(u, "가")["verdict"] == "too_short"


def test_syllable_counters():
    assert en_syllables("hello") == 2
    assert en_syllables("languages") == 3
    assert en_syllables("surprising.") == 3
    assert ko_syllables("안녕하세요, 여러분.") == 8
    assert ko_syllables("MIT에서") == 4
