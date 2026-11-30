from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class VowelViseme:
    """모음의 기호와 시각적 조음 특징인 개구도(openness) 및 원순성(rounding) 2D 좌표를 나타내는 데이터클래스입니다."""
    symbol: str
    openness: float
    rounding: float


_KOREAN_JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ",
    "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ",
    "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]

KOREAN_VOWEL_SPACE: Dict[str, VowelViseme] = {
    "ㅏ": VowelViseme("ㅏ", openness=0.95, rounding=0.15),
    "ㅑ": VowelViseme("ㅑ", openness=0.90, rounding=0.15),
    "ㅐ": VowelViseme("ㅐ", openness=0.80, rounding=0.15),
    "ㅒ": VowelViseme("ㅒ", openness=0.78, rounding=0.15),
    "ㅘ": VowelViseme("ㅘ", openness=0.85, rounding=0.55),
    "ㅙ": VowelViseme("ㅙ", openness=0.78, rounding=0.50),
    "ㅓ": VowelViseme("ㅓ", openness=0.65, rounding=0.25),
    "ㅕ": VowelViseme("ㅕ", openness=0.62, rounding=0.25),
    "ㅔ": VowelViseme("ㅔ", openness=0.55, rounding=0.20),
    "ㅖ": VowelViseme("ㅖ", openness=0.52, rounding=0.20),
    "ㅞ": VowelViseme("ㅞ", openness=0.58, rounding=0.55),
    "ㅗ": VowelViseme("ㅗ", openness=0.45, rounding=0.92),
    "ㅛ": VowelViseme("ㅛ", openness=0.42, rounding=0.92),
    "ㅜ": VowelViseme("ㅜ", openness=0.30, rounding=0.95),
    "ㅠ": VowelViseme("ㅠ", openness=0.28, rounding=0.95),
    "ㅝ": VowelViseme("ㅝ", openness=0.55, rounding=0.75),
    "ㅚ": VowelViseme("ㅚ", openness=0.45, rounding=0.75),
    "ㅟ": VowelViseme("ㅟ", openness=0.28, rounding=0.75),
    "ㅡ": VowelViseme("ㅡ", openness=0.20, rounding=0.10),
    "ㅢ": VowelViseme("ㅢ", openness=0.18, rounding=0.08),
    "ㅣ": VowelViseme("ㅣ", openness=0.15, rounding=0.05),
}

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


ENGLISH_VOWEL_SPACE: Dict[str, VowelViseme] = {
    "AA": VowelViseme("AA", openness=0.95, rounding=0.15),
    "AE": VowelViseme("AE", openness=0.82, rounding=0.15),
    "AH": VowelViseme("AH", openness=0.65, rounding=0.22),
    "EH": VowelViseme("EH", openness=0.58, rounding=0.20),
    "AO": VowelViseme("AO", openness=0.50, rounding=0.88),
    "OW": VowelViseme("OW", openness=0.45, rounding=0.92),
    "UW": VowelViseme("UW", openness=0.30, rounding=0.95),
    "UH": VowelViseme("UH", openness=0.35, rounding=0.82),
    "IY": VowelViseme("IY", openness=0.15, rounding=0.05),
    "IH": VowelViseme("IH", openness=0.22, rounding=0.08),
}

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
    """한국어 문장에서 한글 중성 분해 및 약어·숫자 발음 매핑을 통해 발화 순서대로 2D 모음 시퀀스를 추출합니다."""
    if not text:
        return []

    visemes: List[VowelViseme] = []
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
            visemes.extend(_rule_based_english_word_vowels(tok))

    return visemes


def _rule_based_english_word_vowels(word: str) -> List[VowelViseme]:
    """발음 사전 및 무음 e·이중모음 철자 규칙을 이용해 단일 영어 단어의 모음 시퀀스를 추출합니다."""
    w = word.lower().strip()
    if not w:
        return []
    if w in _EN_WORD_VOWEL_LEXICON:
        return [ENGLISH_VOWEL_SPACE[p] for p in _EN_WORD_VOWEL_LEXICON[w]]

    if len(w) > 3 and w.endswith("e") and not w.endswith(("ee", "le", "re")):
        w = w[:-1]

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
    """영어 문장 전체에서 단어 순서대로 발화 모음(VowelViseme) 시퀀스를 추출합니다."""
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
    """두 모음 간의 2차원 조음 공간(개구도·원순성) 유클리드 거리를 계산합니다."""
    d_open = v1.openness - v2.openness
    d_round = v1.rounding - v2.rounding
    return float(np.sqrt(d_open * d_open + d_round * d_round))


def compute_vowel_dtw_similarity(
    en_text_or_vowels: str | List[VowelViseme],
    ko_text_or_vowels: str | List[VowelViseme],
) -> Tuple[float, float, List[Tuple[int, int]]]:
    """시간축 드리프트 페널티가 반영된 모음 DTW 최적 정렬을 수행하여 정규화된 입모양 동기화 유사도를 반환합니다."""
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

    dtw = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dtw[0, 0] = 0.0
    max_unit_dist = float(np.sqrt(2.0))

    for i in range(1, n + 1):
        rel_i = i / float(n)
        for j in range(1, m + 1):
            rel_j = j / float(m)
            articulatory_dist = vowel_euclidean_distance(v_en[i - 1], v_ko[j - 1])
            temporal_drift = abs(rel_i - rel_j) * 0.35 * max_unit_dist
            local_cost = min(max_unit_dist, articulatory_dist + temporal_drift)

            diag_cost = dtw[i - 1, j - 1] + local_cost
            ins_del_cost = min(dtw[i - 1, j], dtw[i, j - 1]) + local_cost * 1.08
            dtw[i, j] = min(diag_cost, ins_del_cost)

    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((max(0, i - 1), max(0, j - 1)))
        if i > 0 and j > 0:
            steps = [
                (dtw[i - 1, j - 1], i - 1, j - 1),
                (dtw[i - 1, j], i - 1, j),
                (dtw[i, j - 1], i, j - 1),
            ]
            _, i, j = min(steps, key=lambda x: x[0])
        elif i > 0:
            i -= 1
        else:
            j -= 1
    path.reverse()

    path_len = max(1, len(path))
    normalized_cost = float(dtw[n, m]) / (path_len * max_unit_dist)
    similarity = max(0.0, min(1.0, 1.0 - normalized_cost))

    return round(similarity, 4), round(normalized_cost, 4), path
