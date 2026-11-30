"""
중앙 상태 및 체크포인트 데이터 스키마 (dubbing_manifest.json).
4GB VRAM 환경에서 각 Stage가 모델을 언로드한 뒤 디스크를 통해 안전하게 상태를 주고받도록 보장합니다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class GlobalContext(BaseModel):
    topic: str = Field(default="일반 강의 및 정보성 영상", description="영상 전체 주제 요약")
    glossary: Dict[str, str] = Field(default_factory=dict, description="고유명사/전문용어 번역 사전")


class SpeakerProfile(BaseModel):
    speaker_id: str
    persona: str = Field(default="차분하고 명확하게 설명하는 강의 어조 (~합니다 체)")
    reference_audio_path: Optional[str] = None
    reference_text: Optional[str] = None
    reference_duration_sec: float = 0.0
    snr_db: float = 0.0


class DubbingSegment(BaseModel):
    segment_id: int
    speaker_id: str = "SPEAKER_00"
    start_sec: float
    end_sec: float
    orig_duration_sec: float
    trailing_gap_sec: float = 0.0
    allowed_duration_sec: float = 0.0

    # STT & Translation
    source_text: str = ""
    target_char_budget: int = 0
    translation_candidates: List[str] = Field(
        default_factory=list,
        description="Stage 3 LLM이 생성한 K개의 한국어 구어체 번역 후보군",
    )
    translated_text: str = ""
    actual_char_count: int = 0

    # PS-TTS (Zero-VRAM PS-Comet Reranker) 평가 지표
    ps_iso_score: float = 0.0
    ps_vowel_dtw_score: float = 0.0
    ps_semantic_score: float = 0.0
    ps_total_score: float = 0.0

    # TTS & Sync Loop
    tts_attempts: int = 0
    raw_tts_path: Optional[str] = None
    raw_tts_duration_sec: float = 0.0
    duration_ratio: float = 1.0
    needs_retranslation: bool = False
    time_stretch_rate: float = 1.0
    synced_tts_path: Optional[str] = None
    final_start_sec: float = 0.0
    final_end_sec: float = 0.0


class DubbingManifest(BaseModel):
    job_id: str
    source_video: str
    source_lang: str = "en"
    target_lang: str = "ko"
    duration_sec: float = 0.0
    current_stage: str = "INIT"

    # Media Paths
    silent_video_path: Optional[str] = None
    raw_audio_44k_path: Optional[str] = None
    vocals_audio_path: Optional[str] = None
    bgm_audio_path: Optional[str] = None
    dubbed_vocals_master_path: Optional[str] = None
    final_mixed_audio_path: Optional[str] = None
    final_output_video_path: Optional[str] = None

    global_context: GlobalContext = Field(default_factory=GlobalContext)
    speakers: Dict[str, SpeakerProfile] = Field(default_factory=dict)
    segments: List[DubbingSegment] = Field(default_factory=list)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "DubbingManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
