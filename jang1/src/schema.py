from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class GlobalContext(BaseModel):
    """영상 전체 주제 요약과 고유명사·전문용어 영-한 번역 사전을 보관하는 데이터 모델입니다."""
    topic: str = Field(default="일반 강의 및 정보성 영상", description="영상 전체 주제 요약")
    glossary: Dict[str, str] = Field(default_factory=dict, description="고유명사/전문용어 번역 사전")


class SpeakerProfile(BaseModel):
    """화자별 페르소나, 대표/멀티 참조 음성 경로 및 품질 지표, RVC 가중치 경로를 관리하는 모델입니다."""
    speaker_id: str
    persona: str = Field(default="차분하고 명확하게 설명하는 강의 어조 (~합니다 체)")
    reference_audio_path: Optional[str] = None
    reference_text: Optional[str] = None
    reference_duration_sec: float = 0.0
    snr_db: float = 0.0
    multi_reference_audio_paths: List[str] = Field(
        default_factory=list,
        description="화자 임베딩 평균화(Multi-Ref Averaging)를 위한 상위 K개 클린 참조 음성 리스트",
    )
    multi_reference_texts: List[str] = Field(default_factory=list)
    extracted_from_raw_audio: bool = Field(
        default=False,
        description="Demucs 고주파 손실을 피해 원본 raw_44k.wav에서 직접 추출되었는지 여부",
    )
    rvc_model_path: Optional[str] = Field(
        default=None,
        description="Stage 4-B RVC v2 음색 복원용 화자별 가중치(.pth) 경로",
    )
    rvc_index_path: Optional[str] = Field(
        default=None,
        description="Stage 4-B RVC v2 특징 검색 인덱스(.index) 경로",
    )


class DubbingSegment(BaseModel):
    """개별 세그먼트의 타임스탬프, 2-Step 번역 후보군, PS-TTS 점수 및 합성·배속 정보를 담는 모델입니다."""
    segment_id: int
    speaker_id: str = "SPEAKER_00"
    start_sec: float
    end_sec: float
    orig_duration_sec: float
    trailing_gap_sec: float = 0.0
    allowed_duration_sec: float = 0.0

    source_text: str = ""
    target_char_budget: int = 0
    draft_semantic_ko: str = Field(
        default="",
        description="Step 1 슬라이딩 윈도우 문맥 기반으로 생성된 무제약 자연스러운 한국어 1차 번역",
    )
    translation_candidates: List[str] = Field(
        default_factory=list,
        description="Step 2 한국어 내 패러프레이징으로 조율된 K개의 구어체 번역 후보군",
    )
    translated_text: str = ""
    actual_char_count: int = 0

    ps_iso_score: float = 0.0
    ps_vowel_dtw_score: float = 0.0
    ps_semantic_score: float = 0.0
    ps_total_score: float = 0.0

    tts_attempts: int = 0
    raw_tts_path: Optional[str] = None
    rvc_refined_tts_path: Optional[str] = Field(
        default=None,
        description="Stage 4-B RVC v2 성대 음색 변환이 완료된 고충실도 더빙 오디오 경로",
    )
    raw_tts_duration_sec: float = 0.0
    duration_ratio: float = 1.0
    needs_retranslation: bool = False
    time_stretch_rate: float = 1.0
    synced_tts_path: Optional[str] = None
    final_start_sec: float = 0.0
    final_end_sec: float = 0.0


class DubbingManifest(BaseModel):
    """파이프라인 진행 단계, 입출력 미디어 경로, 화자 및 전체 세그먼트 상태를 통합 관리하는 체크포인트 모델입니다."""
    job_id: str
    source_video: str
    source_lang: str = "en"
    target_lang: str = "ko"
    duration_sec: float = 0.0
    current_stage: str = "INIT"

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
        """현재 매니페스트 상태를 지정된 경로에 UTF-8 JSON 파일로 저장합니다."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "DubbingManifest":
        """지정된 JSON 체크포인트 파일을 읽어 DubbingManifest 인스턴스로 복원합니다."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
