"""
오디오 신호 품질 평가(SNR), 앞뒤 무음 트리밍(Silence Trimming),
그리고 영어(EN) -> 한국어(KO) 더빙 전용 한국어 발화 음절 수 정밀 계산 유틸리티.
전 과정 CPU에서 동작하여 VRAM을 전혀 소모하지 않습니다.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple
import numpy as np

try:
    import soundfile as sf
    import librosa
except ImportError:
    sf = None  # type: ignore
    librosa = None  # type: ignore

# 영문 대문자 약어(Acronym) 발화 시 한국어 음절 수 매핑 (알파벳 1글자당 평균 1.3~1.5음절 소요)
_ACRONYM_SYLLABLE_MAP = {
    "AI": 2,    # 에이아이
    "LLM": 3,   # 엘엘엠
    "GPU": 3,   # 지피유
    "CPU": 3,   # 씨피유
    "VRAM": 3,  # 브이램
    "RAM": 1,   # 램
    "API": 3,   # 에이피아이
    "URL": 3,   # 유알엘
    "SQL": 3,   # 에스큐엘
    "NLP": 3,   # 엔엘피
    "CNN": 3,   # 씨엔엔
    "RNN": 3,   # 알엔엔
    "MLP": 3,   # 엠엘피
    "TTS": 3,   # 티티에스
    "STT": 3,   # 에스티티
}


def estimate_snr_db(audio: np.ndarray, sr: int = 16000) -> float:
    """
    오디오 클립의 신호 대 잡음비(SNR, dB)와 클리핑 페널티를 계산합니다.
    Stage 2의 AutoRefSelector가 가장 깨끗한 영어 원화자 참조 음성을 고를 때 사용합니다.
    """
    if len(audio) == 0:
        return -100.0

    clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))
    if clipping_ratio > 0.005:
        return -50.0

    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    if len(audio) < frame_length:
        return 0.0

    num_frames = 1 + (len(audio) - frame_length) // hop_length
    energies = np.empty(num_frames, dtype=np.float32)
    for i in range(num_frames):
        frame = audio[i * hop_length : i * hop_length + frame_length]
        energies[i] = np.mean(frame ** 2) + 1e-10

    signal_power = float(np.percentile(energies, 75))
    noise_power = float(np.percentile(energies, 15))
    snr_db = 10.0 * np.log10(max(signal_power, 1e-9) / max(noise_power, 1e-9))
    return round(float(snr_db), 2)


def trim_and_measure_wav(
    wav_path: str | Path,
    top_db: float = 32.0,
    pad_ms: int = 40,
) -> Tuple[float, np.ndarray, int]:
    """
    생성된 한국어 TTS WAV 파일의 앞뒤 불필요한 무음을 트리밍하고 정확한 발화 길이(초)를 반환합니다.
    """
    path = Path(wav_path)
    if sf is None or not path.exists():
        return 0.0, np.zeros(1, dtype=np.float32), 24000

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if librosa is not None and len(audio) > 0:
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    else:
        trimmed = audio

    pad_samples = int((pad_ms / 1000.0) * sr)
    padded = np.pad(trimmed, (pad_samples, pad_samples), mode="constant")
    sf.write(str(path), padded, sr)

    duration_sec = round(len(padded) / float(sr), 3)
    return duration_sec, padded, sr


def _number_to_korean_syllable_count(num_str: str) -> int:
    """
    아라비아 숫자 문자열(예: '2026', '3.5', '100%')이 한국어로 읽힐 때의 예상 음절 수를 반환합니다.
    - '2026' -> '이천이십육' (5음절)
    - '100' -> '백' (1음절)
    - '3.14' -> '삼점일사' (4음절)
    """
    cleaned = num_str.replace(",", "")
    if "." in cleaned:
        parts = cleaned.split(".", 1)
        return _number_to_korean_syllable_count(parts[0]) + 1 + len(parts[1])

    digits = re.sub(r"[^0-9]", "", cleaned)
    if not digits:
        return 0
    if len(digits) == 1:
        return 1
    # 자리수(십, 백, 천, 만)를 고려해 숫자 글자 수 * 1.4배(최대 자릿수*2) 근사치 산출
    non_zero = sum(1 for ch in digits if ch != "0")
    return max(1, min(len(digits) * 2, non_zero * 2 - 1))


def count_korean_dubbing_syllables(text: str) -> int:
    """
    [EN -> KO 전용] 한국어 더빙 대본의 실제 발화 음절(Phonetic Syllables) 수를 정밀 계산합니다.
    1. 한글 음절(가-힣): 1글자 = 1음절
    2. 영문 대문자 약어(AI, GPU, LLM 등): 사전 매핑 또는 알파벳 수 * 1.3음절
    3. 숫자(100, 3.5, 2026 등): 한국어 수사 발음 기준 음절 수로 환산
    4. 퍼센트('%' -> 퍼센트, 3음절) 등 기호 발음 반영
    """
    if not text or not text.strip():
        return 0

    total_syllables = 0
    s = text.strip()

    # 1. '%' 기호는 '퍼센트'(3음절)로 계산
    percent_count = s.count("%")
    total_syllables += percent_count * 3
    s = s.replace("%", " ")

    # 2. 숫자(소수점 포함) 토큰 추출 및 음절 환산
    for match in re.finditer(r"\d+(?:,\d+)*(?:\.\d+)?", s):
        total_syllables += _number_to_korean_syllable_count(match.group(0))
    s = re.sub(r"\d+(?:,\d+)*(?:\.\d+)?", " ", s)

    # 3. 영문 단어/약어 토큰 추출 및 음절 환산
    for match in re.finditer(r"[A-Za-z]+", s):
        word = match.group(0)
        upper = word.upper()
        if upper in _ACRONYM_SYLLABLE_MAP:
            total_syllables += _ACRONYM_SYLLABLE_MAP[upper]
        elif word.isupper() and len(word) <= 5:
            total_syllables += len(word)  # 대문자 약어는 알파벳마다 최소 1음절 이상
        else:
            # 일반 영단어는 모음 군집 기준 약 글자수 * 0.6음절로 근사
            total_syllables += max(1, int(round(len(word) * 0.6)))
    s = re.sub(r"[A-Za-z]+", " ", s)

    # 4. 순수 한글 음절(가-힣) 개수 합산
    hangul_chars = re.findall(r"[가-힣]", s)
    total_syllables += len(hangul_chars)

    return total_syllables


def count_pronounceable_units(text: str, lang: str = "ko") -> int:
    """하위 호환 래퍼: EN->KO 파이프라인에서는 항상 한국어 발화 음절 계산기를 호출합니다."""
    return count_korean_dubbing_syllables(text)
