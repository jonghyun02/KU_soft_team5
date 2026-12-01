"""길이 예산: 영어 원문 발화 시간 → 한국어 번역문 음절 수 범위."""
from __future__ import annotations

import math
import re

from .schema import AgentConfig

_HANGUL = re.compile(r"[가-힣]")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_DIGITS = re.compile(r"\d+")


def en_syllables(word: str) -> int:
    """영어 음절 수 휴리스틱(모음 군집 기반). 사전 없이 ±10% 정도."""
    w = word.lower()
    digits = _DIGITS.findall(w)
    if digits and not re.search(r"[a-z]", w):
        return max(1, round(sum(len(d) for d in digits) * 1.4))  # 1990 → nineteen ninety
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 0
    c = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and c > 1:
        c -= 1
    if w.endswith("ed") and not w.endswith(("ted", "ded")) and c > 1:
        c -= 1
    if w.endswith("es") and not w.endswith(("ses", "zes", "ces", "ges", "shes", "ches", "xes")) and c > 1:
        c -= 1
    return max(1, c)


def ko_syllables(text: str) -> int:
    """한국어 번역문의 발화 음절 수 근사(한글 음절 + 영문/숫자 낭독 길이)."""
    n = len(_HANGUL.findall(text))
    n += sum(max(1, math.ceil(len(m) / 2.5)) for m in _LATIN_WORD.findall(text))
    n += sum(round(len(m) * 1.5) for m in _DIGITS.findall(text))
    return n


def korean_rate(local_rate: float, speaker_rate: float, cfg: AgentConfig) -> float:
    """화자 성향(전체 속도)과 이 구간 속도를 반반 섞어 한국어 목표 속도 산출."""
    blend = 0.5 * speaker_rate + 0.5 * local_rate
    r = cfg.ko_base_rate * (blend / cfg.en_base_rate) if blend > 0 else cfg.ko_base_rate
    return min(cfg.ko_rate_max, max(cfg.ko_rate_min, r))


def budget(net_speech: float, window: float, local_rate: float, speaker_rate: float,
           mode: str, cfg: AgentConfig) -> dict:
    tol = cfg.tolerance.get(mode, cfg.tolerance["unknown"])
    rate = korean_rate(local_rate, speaker_rate, cfg)
    ideal = max(1, round(net_speech * rate))
    return {
        "ko_rate_sps": round(rate, 2),
        "tolerance": tol,
        "target_syllables": {
            "min": max(1, math.floor(ideal * (1 - tol))),
            "ideal": ideal,
            "max": math.ceil(ideal * (1 + tol)),
        },
        "target_duration": round(window, 3),
        "duration_range": [round(window * (1 - tol), 3), round(window * (1 + tol), 3)],
    }


def check_fit(unit: dict, ko_text: str) -> dict:
    """MT 결과가 예산에 맞는지 검사 → Dubbing-aware MT 재시도 루프에서 사용."""
    tb = unit["timing"]["target_syllables"]
    n = ko_syllables(ko_text)
    ratio = n / tb["ideal"] if tb["ideal"] else float("inf")
    if n > tb["max"]:
        verdict, delta = "too_long", n - tb["ideal"]
        advice = f"약 {delta}음절 줄이세요 (현재 {n}, 목표 {tb['ideal']}, 최대 {tb['max']})"
    elif n < tb["min"]:
        verdict, delta = "too_short", tb["ideal"] - n
        advice = f"약 {delta}음절 늘리세요 (현재 {n}, 목표 {tb['ideal']}, 최소 {tb['min']})"
    else:
        verdict, advice = "ok", "예산 범위 안"
    return {"syllables": n, "ratio": round(ratio, 3), "verdict": verdict, "advice": advice}
