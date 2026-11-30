"""
영-한 교차 언어 모음(Vowel) 2D 조음/시각적 입모양(Viseme) 추출기 및 DTW(Dynamic Time Warping) 정렬기.
- 외부 무거운 G2P나 GPU 모델을 전혀 사용하지 않고 순수 Python + NumPy(100% CPU, VRAM 0MB)만으로
  영어 원문과 한국어 번역 후보 문장 간의 시각적 입모양(개구도 Openness & 원순성 Rounding) 동기화 점수를 계산합니다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class VowelViseme:
    """
    모음의 시각적·조음적 2차원 특징 좌표:
    - symbol: 모음 기호 (한글 중성 또는 영어 모음 클래스)
    - openness: 입을 위아래로 벌리는 정도 (Jaw Openness, 0.0 ~ 1.0)
    - rounding: 입술을 둥글게 오므리는 정도 (Lip Rounding, 0.0 ~ 1.0)
    """
    symbol: str
    openness: float
    rounding: float


# ---------------------------------------------------------------------------
# 1. 한국어 중성(모음 21종) 유니코드 테이블 및 2D 조음/입모양 좌표 매핑
# ---------------------------------------------------------------------------
_KOREAN_JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ",
    "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ",
    "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]

KOREAN_VOWEL_SPACE: Dict[str, VowelViseme] = {
    # 대개구 비원순 (입을 크게 벌림: 아, 야, 애, 얘, 와)
    "ㅏ": VowelViseme("ㅏ", openness=0.95, rounding=0.15),
    "ㅑ": VowelViseme("ㅑ", openness=0.90, rounding=0.15),
    "ㅐ": VowelViseme("ㅐ", openness=0.80, rounding=0.15),
    "ㅒ": VowelViseme("ㅒ", openness=0.78, rounding=0.15),
    "ㅘ": VowelViseme("ㅘ", openness=0.85, rounding=0.55),
    "ㅙ": VowelViseme("ㅙ", openness=0.78, rounding=0.50),
    # 중개구 평순 (입을 중간 정도 벌림: 어, 여, 에, 예)
    "ㅓ": VowelViseme("ㅓ", openness=0.65, rounding=0.25),
    "ㅕ": VowelViseme("ㅕ", openness=0.62, rounding=0.25),
    "ㅔ": VowelViseme("ㅔ", openness=0.55, rounding=0.20),
    "ㅖ": VowelViseme("ㅖ", openness=0.52, rounding=0.20),
    "ㅞ": VowelViseme("ㅞ", openness=0.58, rounding=0.55),
    # 원순 모음 (입술을 둥글게 모음: 오, 요, 우, 유, 워, 외, 위)
    "ㅗ": VowelViseme("ㅗ", openness=0.45, rounding=0.92),
    "ㅛ": VowelViseme("ㅛ", openness=0.42, rounding=0.92),
    "ㅜ": VowelViseme("ㅜ", openness=0.30, rounding=0.95),
    "ㅠ": VowelViseme("ㅠ", openness=0.28, rounding=0.95),
    "ㅝ": VowelViseme("ㅝ", openness=0.55, rounding=0.75),
    "ㅚ": VowelViseme("ㅚ", openness=0.45, rounding=0.75),
    "ㅟ": VowelViseme("ㅟ", openness=0.28, rounding=0.75),
    # 폐모음 평순 (입을 거의 다물거나 옆으로 당김: 이, 으, 의)
    "ㅡ": VowelViseme("ㅡ", openness=0.20, rounding=0.10),
    "ㅢ": VowelViseme("ㅢ", openness=0.18, rounding=0.08),
    "ㅣ": VowelViseme("ㅣ", openness=0.15, rounding=0.05),
}

# 영문 약어 및 숫자가 한국어로 읽힐 때의 모음 시퀀스 사전
_KO_SPECIAL_VOWEL_MAP: Dict[str, List[str]] = {
    "AI": ["ㅔ", "ㅣ", "ㅏ", "ㅣ"],
    "LLM": ["ㅔ", "ㅔ", "ㅔ"],
    "GPU": ["ㅣ", "ㅣ", "ㅠ"],
    "CPU": ["ㅣ", "ㅣ", "ㅠ"],
    "VRAM": ["ㅡ", "ㅣ", "ㅐ"],
    "API": ["ㅔ", "ㅣ", "ㅣ", "ㅏ", "ㅣ"],
    "NLP": ["ㅔ", "ㅔ", "ㅣ"],
    "TTS": ["ㅣ", "ㅣ", "ㅔ", "ㅡ"],
    "STT": ["ㅔ", "ㅡ", "ㅣ", "ㅣ"],
    "0": ["ㅕ"], "1": ["ㅣ"], "2": ["ㅣ"], "3": ["ㅏ"], "4": ["ㅏ"],
    "5": ["ㅗ"], "6": ["ㅠ"], "7": ["ㅣ"], "8": ["ㅏ"], "9": ["ㅜ"],
}


# ---------------------------------------------------------------------------
# 2. 영어(EN) 모음 클러스터 규칙 기반 G2P 및 2D 조음/입모양 좌표 매핑
# ---------------------------------------------------------------------------
ENGLISH_VOWEL_SPACE: Dict[str, VowelViseme] = {
    "AA": VowelViseme("AA", openness=0.95, rounding=0.15),  # father, hot, start (ㅏ)
    "AE": VowelViseme("AE", openness=0.82, rounding=0.15),  # cat, map, attention (ㅐ)
    "AH": VowelViseme("AH", openness=0.65, rounding=0.22),  # but, sun, the (ㅓ)
    "EH": VowelViseme("EH", openness=0.58, rounding=0.20),  # bed, net, model (ㅔ)
    "AO": VowelViseme("AO", openness=0.50, rounding=0.88),  # thought, law, core (ㅗ/ㅓ)
    "OW": VowelViseme("OW", openness=0.45, rounding=0.92),  # go, code, token (ㅗ)
    "UW": VowelViseme("UW", openness=0.30, rounding=0.95),  # too, loop, move (ㅜ)
    "UH": VowelViseme("UH", openness=0.35, rounding=0.82),  # book, look, good (ㅜ)
    "IY": VowelViseme("IY", openness=0.15, rounding=0.05),  # see, deep, key (ㅣ)
    "IH": VowelViseme("IH", openness=0.22, rounding=0.08),  # sit, in, this (ㅣ/ㅡ)
}

# 자주 쓰이는 영어 강의 핵심 어휘의 정확한 모음 시퀀스 사전 (Rule-based G2P 보강용)
_EN_WORD_VOWEL_LEXICON: Dict[str, List[str]] = {
    "welcome": ["EH", "AH"],
    "back": ["AE"],
    "everyone": ["EH", "IY", "AH"],
    "today": ["UW", "EH"],
    "we": ["IY"],
    "will": ["IH"],
    "look": ["UH"],
    "at": ["AE"],
    "the": ["AH"],
    "core": ["AO"],
    "mechanism": ["EH", "AH", "IH", "AH"],
    "behind": ["IH", "AA"],
    "modern": ["AA", "AH"],
    "large": ["AA"],
    "language": ["AE", "IH"],
    "models": ["AA", "AH"],
    "model": ["AA", "AH"],
    "transformer": ["AE", "AO", "AH"],
    "attention": ["AH", "EH", "AH"],
    "self": ["EH"],
    "neural": ["UH", "AH"],
    "network": ["EH", "AH"],
    "networks": ["EH", "AH"],
    "deep": ["IY"],
    "learning": ["AH", "IH"],
    "lecture": ["EH", "AH"],
    "video": ["IH", "IY", "OW"],
    "explore": ["IH", "AO"],
    "how": ["AA", "UW"],
    "works": ["AH"],
    "inside": ["IH", "AA"],
    "memory": ["EH", "AH", "IY"],
}


def extract_korean_vowels(text: str) -> List[VowelViseme]:
    """
    한국어 문장에서 발화 순서대로 중성(모음) 시퀀스를 추출하여 2D VowelViseme 리스트로 반환합니다.
    (영문 대문자 약어 및 아라비아 숫자의 한국어 발음 모음까지 자동 변환합니다.)
    """
    if not text:
        return []

    visemes: List[VowelViseme] = []
    # 토큰 단위로 순회하며 영문 약어, 숫자, 한글 음절을 순서대로 처리
    tokens = re.findall(r"[A-Za-z]+|\d+|[가-힣]", text)
    for tok in tokens:
        upper = tok.upper()
        if upper in _KO_SPECIAL_VOWEL_MAP:
            for v_sym in _KO_SPECIAL_VOWEL_MAP[upper]:
                visemes.append(KOREAN_VOWEL_SPACE[v_sym])
        elif tok.isdigit():
            for ch in tok:
                v_sym = _KO_SPECIAL_VOWEL_MAP.get(ch, ["ㅡ"])[0]
                visemes.append(KOREAN_VOWEL_SPACE[v_sym])
        elif len(tok) == 1 and "가" <= tok <= "힣":
            code = ord(tok) - 0xAC00
            jungsung_idx = (code // 28) % 21
            v_sym = _KOREAN_JUNGSUNG_LIST[jungsung_idx]
            visemes.append(KOREAN_VOWEL_SPACE[v_sym])
        elif tok.isalpha():
            # 사전에 없는 일반 영문 표기는 영어 모음 추출기로 폴백
            visemes.extend(_rule_based_english_word_vowels(tok))

    return visemes


def _rule_based_english_word_vowels(word: str) -> List[VowelViseme]:
    """영어 단어에서 사전 또는 철자 모음 군집(Digraph) 규칙으로 영어 모음 시퀀스를 추출합니다."""
    w = word.lower().strip()
    if not w:
        return []
    if w in _EN_WORD_VOWEL_LEXICON:
        return [ENGLISH_VOWEL_SPACE[p] for p in _EN_WORD_VOWEL_LEXICON[w]]

    # 단어 끝의 무음 'e' (Silent-e, 예: make, time, code) 제거 (단, 3글자 이하 be, we 등은 유지)
    if len(w) > 3 and w.endswith("e") and not w.endswith(("ee", "le", "re")):
        w = w[:-1]

    # 이중모음 및 주요 모음 클러스터 패턴 매칭
    pattern = re.compile(r"oo|ee|ea|ou|ow|oa|ai|ay|au|aw|oi|oy|[aeiouy]")
    matches = pattern.findall(w)

    mapping = {
        "oo": "UW", "ee": "IY", "ea": "IY",
        "ou": "AA", "ow": "OW", "oa": "OW",
        "ai": "EH", "ay": "EH", "au": "AO", "aw": "AO",
        "oi": "AO", "oy": "AO",
        "a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH", "y": "IY",
    }
    result: List[VowelViseme] = []
    for m in matches:
        arp = mapping.get(m, "AH")
        result.append(ENGLISH_VOWEL_SPACE[arp])

    if not result:
        result.append(ENGLISH_VOWEL_SPACE["AH"])
    return result


def extract_english_vowels(text: str) -> List[VowelViseme]:
    """영어 원문 문장에서 단어 순서대로 영어 발화 모음(VowelViseme) 시퀀스를 추출합니다."""
    if not text:
        return []
    words = re.findall(r"[A-Za-z]+|\d+", text)
    visemes: List[VowelViseme] = []
    for w in words:
        if w.isdigit():
            for _ in w:
                visemes.append(ENGLISH_VOWEL_SPACE["AH"])
        else:
            visemes.extend(_rule_based_english_word_vowels(w))
    return visemes


def vowel_euclidean_distance(v1: VowelViseme, v2: VowelViseme) -> float:
    """
    두 모음 간의 2D 조음/입모양 거리(개구도 차이 + 원순성 차이)를 계산합니다.
    최대 가능 거리는 sqrt(1^2 + 1^2) = sqrt(2) ≈ 1.4142 입니다.
    """
    d_open = v1.openness - v2.openness
    d_round = v1.rounding - v2.rounding
    return float(np.sqrt(d_open * d_open + d_round * d_round))


def compute_vowel_dtw_similarity(
    en_text_or_vowels: str | List[VowelViseme],
    ko_text_or_vowels: str | List[VowelViseme],
) -> Tuple[float, float, List[Tuple[int, int]]]:
    """
    [PS-TTS 핵심 알고리즘]
    영어 원문 모음 시퀀스(V_en)와 한국어 번역 후보 모음 시퀀스(V_ko) 간의
    DTW(Dynamic Time Warping) 최적 정렬 경로 및 정규화된 입모양 동기화 유사도(0.0 ~ 1.0)를 계산합니다.

    Returns:
        (similarity_score, normalized_dtw_cost, alignment_path)
    """
    v_en = (
        extract_english_vowels(en_text_or_vowels)
        if isinstance(en_text_or_vowels, str)
        else en_text_or_vowels
    )
    v_ko = (
        extract_korean_vowels(ko_text_or_vowels)
        if isinstance(ko_text_or_vowels, str)
        else ko_text_or_vowels
    )

    n, m = len(v_en), len(v_ko)
    if n == 0 or m == 0:
        return 0.0, 1.0, []

    # DTW 비용 행렬 (n+1) x (m+1) 초기화
    dtw = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = vowel_euclidean_distance(v_en[i - 1], v_ko[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

    # 최적 정렬 경로(Alignment Path) 역추적
    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = [
            (dtw[i - 1, j - 1], i - 1, j - 1),
            (dtw[i - 1, j], i - 1, j),
            (dtw[i, j - 1], i, j - 1),
        ]
        _, i, j = min(steps, key=lambda x: x[0])
    path.reverse()

    # 경로 길이 및 최대 거리(sqrt(2))로 정규화하여 [0.0, 1.0] 사이의 유사도 점수로 변환
    path_len = max(1, len(path))
    max_possible_unit_dist = float(np.sqrt(2.0))
    normalized_cost = float(dtw[n, m]) / (path_len * max_possible_unit_dist)
    similarity = max(0.0, min(1.0, 1.0 - normalized_cost))

    return round(similarity, 4), round(normalized_cost, 4), path
