from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple
import numpy as np

try:
    import soundfile as sf
    import librosa
except ImportError:
    sf = None
    librosa = None

_ACRONYM_SYLLABLE_MAP = {
    "AI": 2,
    "LLM": 3,
    "GPU": 3,
    "CPU": 3,
    "VRAM": 3,
    "RAM": 1,
    "API": 3,
    "URL": 3,
    "SQL": 3,
    "NLP": 3,
    "CNN": 3,
    "RNN": 3,
    "MLP": 3,
    "TTS": 3,
    "STT": 3,
}


def estimate_snr_db(audio: np.ndarray, sr: int = 16000) -> float:
    """오디오 클립의 클리핑 여부를 확인하고 프레임 에너지 분위수 비율로 신호 대 잡음비(SNR, dB)를 계산합니다."""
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
    write_back: bool = True,
) -> Tuple[float, np.ndarray, int]:
    """WAV 파일의 앞뒤 무음을 제거하고 일정 안전 패딩을 부여한 실제 발화 길이(초)를 반환합니다."""
    path = Path(wav_path)
    if sf is None or not path.exists():
        return 0.0, np.zeros(1, dtype=np.float32), 24000

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) == 0 or float(np.max(np.abs(audio))) < 1e-5:
        return 0.0, audio, sr

    if librosa is not None:
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    else:
        amp_thresh = float(np.max(np.abs(audio))) * (10.0 ** (-top_db / 20.0))
        non_silent = np.flatnonzero(np.abs(audio) > amp_thresh)
        trimmed = audio[non_silent[0] : non_silent[-1] + 1] if len(non_silent) > 0 else audio

    pad_samples = int((pad_ms / 1000.0) * sr)
    padded = np.pad(trimmed, (pad_samples, pad_samples), mode="constant")
    if write_back:
        sf.write(str(path), padded, sr)

    duration_sec = round(len(padded) / float(sr), 3)
    return duration_sec, padded, sr


def _number_to_korean_syllable_count(num_str: str) -> int:
    """아라비아 숫자 문자열(정수·소수)이 한국어 수사로 발음될 때의 예상 음절 수를 계산합니다."""
    cleaned = num_str.replace(",", "")
    if "." in cleaned:
        parts = cleaned.split(".", 1)
        return _number_to_korean_syllable_count(parts[0]) + 1 + len(parts[1])

    digits = re.sub(r"[^0-9]", "", cleaned)
    if not digits:
        return 0
    if len(digits) == 1:
        return 1
    non_zero = sum(1 for ch in digits if ch != "0")
    return max(1, min(len(digits) * 2, non_zero * 2 - 1))


def count_korean_dubbing_syllables(text: str) -> int:
    """한글 음절, 숫자 수사, 영문 약어 발음 및 기호를 합산하여 한국어 대사의 실제 발화 음절 수를 정밀 산출합니다."""
    if not text or not text.strip():
        return 0

    total_syllables = 0
    s = text.strip()

    percent_count = s.count("%")
    total_syllables += percent_count * 3
    s = s.replace("%", " ")

    for match in re.finditer(r"\d+(?:,\d+)*(?:\.\d+)?", s):
        total_syllables += _number_to_korean_syllable_count(match.group(0))
    s = re.sub(r"\d+(?:,\d+)*(?:\.\d+)?", " ", s)

    for match in re.finditer(r"[A-Za-z]+", s):
        word = match.group(0)
        upper = word.upper()
        if upper in _ACRONYM_SYLLABLE_MAP:
            total_syllables += _ACRONYM_SYLLABLE_MAP[upper]
        elif word.isupper() and len(word) <= 5:
            total_syllables += len(word)
        else:
            total_syllables += max(1, int(round(len(word) * 0.6)))
    s = re.sub(r"[A-Za-z]+", " ", s)

    hangul_chars = re.findall(r"[가-힣]", s)
    total_syllables += len(hangul_chars)

    return total_syllables


def count_pronounceable_units(text: str, lang: str = "ko") -> int:
    """한국어 실제 발화 음절 계산기를 호출하는 하위 호환 래퍼 함수입니다."""
    return count_korean_dubbing_syllables(text)
