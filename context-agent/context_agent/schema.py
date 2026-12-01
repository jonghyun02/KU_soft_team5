"""공용 데이터 구조."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Word:
    text: str
    start: float
    end: float
    score: float = 1.0
    interpolated: bool = False  # WhisperX가 타임스탬프를 못 붙인 단어(숫자 등)를 보간했는지

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Pause:
    after_idx: int      # words[after_idx] 와 words[after_idx+1] 사이의 쉼
    start: float
    end: float
    source: str         # "gap" | "vad" | "gap+vad"

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)

    def strength(self, long_pause: float) -> str:
        return "long" if self.dur >= long_pause else "short"


@dataclass
class AgentConfig:
    # --- 쉼 탐지 ---
    min_pause: float = 0.25          # 이 이상 비면 쉼 후보
    long_pause: float = 0.60         # 이 이상이면 강한 경계
    vad_frame_ms: float = 20.0
    vad_silence_ratio: float = 0.5   # gap 구간 중 무음 비율이 이 이상이어야 진짜 쉼으로 인정
    # --- 유닛 분할 ---
    min_unit: float = 1.2            # 너무 짧은 유닛은 이웃과 병합
    max_unit: float = 8.0            # 너무 긴 유닛은 내부 쉼/쉼표에서 분할
    # --- 입술 판정 ---
    min_det_score: float = 0.5
    frontal_yaw: float = 30.0
    max_visible_yaw: float = 60.0
    min_face_height: float = 0.06    # 프레임 높이 대비 얼굴 높이
    face_smooth_sec: float = 0.5
    full_ratio: float = 0.7
    partial_ratio: float = 0.3
    # --- 길이 예산 ---
    en_base_rate: float = 4.5        # 영어 평균 발화 속도(음절/초)
    ko_base_rate: float = 6.5        # 한국어 자연 발화 속도(음절/초)
    ko_rate_min: float = 5.0
    ko_rate_max: float = 8.5
    tolerance: dict = field(default_factory=lambda: {
        "full": 0.05,      # 입이 보임 → 원본 길이 ±5%
        "partial": 0.15,
        "off": 0.30,       # 입이 안 보임 → 보이스오버라 여유
        "unknown": 0.15,
    })
    register: str = "formal_polite"  # TED 강연 → 합니다/해요체
    context_window: int = 1          # 앞뒤 몇 개 유닛 텍스트를 컨텍스트로 붙일지

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FaceStats:
    mode: str
    full_ratio: float
    partial_ratio: float
    off_ratio: float
    n_frames: int


@dataclass
class Unit:
    id: int
    i: int                 # 첫 단어 인덱스
    j: int                 # 마지막 단어 인덱스(포함)
    start: float = 0.0
    end: float = 0.0
    text: str = ""
    face: Optional[FaceStats] = None
