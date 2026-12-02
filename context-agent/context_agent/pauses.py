"""쉼(pause) 탐지: WhisperX 단어 간 gap + 보컬 stem 에너지 VAD 교차 검증."""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .schema import AgentConfig, Pause, Word


@dataclass
class VadTrack:
    hop: float                 # 프레임 간격(초)
    active: np.ndarray         # bool, True = 발화

    def silence_ratio(self, t0: float, t1: float) -> float:
        if t1 <= t0:
            return 0.0
        a, b = int(t0 / self.hop), int(np.ceil(t1 / self.hop))
        seg = self.active[max(0, a):max(0, b)]
        return float(1.0 - seg.mean()) if seg.size else 1.0

    def silences(self, min_dur: float) -> list[tuple[float, float]]:
        out, n, k = [], len(self.active), 0
        while k < n:
            if self.active[k]:
                k += 1
                continue
            s = k
            while k < n and not self.active[k]:
                k += 1
            if (k - s) * self.hop >= min_dur:
                out.append((s * self.hop, k * self.hop))
        return out


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # 있으면 float/24bit 등 모두 처리
        x, sr = sf.read(str(path), always_2d=True)
        return x.mean(axis=1).astype(np.float32), sr
    except ImportError:
        pass
    with wave.open(str(path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"지원하지 않는 WAV 샘플 폭: {sw} bytes (soundfile 설치 시 처리 가능)")
    return x.reshape(-1, ch).mean(axis=1), sr


def energy_vad(path_or_signal, cfg: AgentConfig, sr: Optional[int] = None) -> VadTrack:
    """보컬 stem RMS 기반 VAD.

    분리된 보컬 트랙은 배경음이 빠져 있어서 단순 에너지 임계값으로도 쉼이 잘 잡힌다.
    임계값 = 노이즈 플로어(10퍼센타일)와 발화 레벨(90퍼센타일) 사이 35% 지점.
    """
    if isinstance(path_or_signal, (str, Path)):
        x, sr = _read_wav_mono(Path(path_or_signal))
    else:
        x = np.asarray(path_or_signal, dtype=np.float32)
        assert sr is not None, "신호 배열을 넘길 때는 sr 필요"
    hop_n = max(1, int(sr * cfg.vad_frame_ms / 1000))
    n = len(x) // hop_n
    frames = x[: n * hop_n].reshape(n, hop_n)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    floor, peak = np.percentile(db, 10), np.percentile(db, 90)
    thr = floor + 0.35 * (peak - floor)
    active = db > thr
    # 3프레임(60ms) 이하 튐/구멍 제거
    active = _close_open(active, 3)
    return VadTrack(hop=hop_n / sr, active=active)


def _close_open(mask: np.ndarray, k: int) -> np.ndarray:
    m = mask.copy()
    for target in (False, True):  # 짧은 무음 구멍 메우고, 짧은 발화 튐 제거
        n, i = len(m), 0
        while i < n:
            if m[i] != target:
                i += 1
                continue
            s = i
            while i < n and m[i] == target:
                i += 1
            if i - s <= k and s > 0 and i < n:
                m[s:i] = not target
    return m


def detect_pauses(words: list[Word], cfg: AgentConfig, vad: Optional[VadTrack] = None) -> dict[int, Pause]:
    """단어 경계별 쉼. key = after_idx."""
    pauses: dict[int, Pause] = {}

    # 1) WhisperX gap 기반
    for i in range(len(words) - 1):
        g0, g1 = words[i].end, words[i + 1].start
        if g1 - g0 < cfg.min_pause:
            continue
        if vad is not None and g1 - g0 < cfg.long_pause:
            # 짧은 gap은 VAD로 확인: 실제로 소리가 이어지면(정렬 오차) 쉼 아님
            if vad.silence_ratio(g0, g1) < cfg.vad_silence_ratio:
                continue
        pauses[i] = Pause(i, g0, g1, "gap")

    # 2) VAD 기반: WhisperX가 단어 end를 무음 위로 늘려 놓아 gap이 안 보이는 쉼 복구
    if vad is not None and len(words) > 1:
        mids = np.array([(w.start + w.end) / 2 for w in words])
        for s0, s1 in vad.silences(cfg.min_pause):
            c = (s0 + s1) / 2
            i = int(np.searchsorted(mids, c)) - 1  # c 직전 단어
            if i < 0 or i >= len(words) - 1:
                continue
            # 무음이 한 단어 내부 깊숙이 있으면(긴 모음 등) 경계로 보지 않음
            if not (words[i].start < c < words[i + 1].end):
                continue
            s0c, s1c = max(s0, words[i].start), min(s1, words[i + 1].end)
            if s1c - s0c < cfg.min_pause:
                continue
            if i in pauses:
                p = pauses[i]
                if s1c - s0c > p.dur:
                    pauses[i] = Pause(i, s0c, s1c, "gap+vad")
                else:
                    p.source = "gap+vad"
            else:
                pauses[i] = Pause(i, s0c, s1c, "vad")
    return pauses
