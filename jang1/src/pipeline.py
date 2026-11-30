"""
4GB VRAM 환경을 위한 Batch Ping-Pong & Strict Sequential Auto-Dubbing 오케스트레이터.
각 단계가 끝날 때마다 dubbing_manifest.json 체크포인트를 저장하고 GPU VRAM을 완전히 비웁니다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

from src.schema import DubbingManifest
from src.stages.s0_media import MediaProcessor
from src.stages.s1_preprocess import AudioPreprocessor
from src.stages.s2_stt_ref import TranscriberAndRefSelector
from src.stages.s3_translator import IsochronousTranslator
from src.stages.s4_tts_sync import VoiceClonerTTS
from src.stages.s5_post_mix import AudioPostProcessorAndMixer
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


class AutoDubbingPipeline:
    """
    원본 영상 입력부터 최종 다국어 더빙 영상 출력까지 수동 개입 없이
    4GB VRAM 예산(Peak <= 2.65GB) 안에서 자동 실행하는 End-to-End 파이프라인.
    """

    def __init__(self, config_path: str | Path, work_dir: str | Path = "workspace") -> None:
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = yaml.safe_load(
            self.config_path.read_text(encoding="utf-8")
        )
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.work_dir / "dubbing_manifest.json"

        # Stage 인스턴스 초기화 (모델 가중치는 각 Stage의 run() 내부에서만 지연 로드 후 즉시 해제됨)
        self.s0_media = MediaProcessor(self.config, self.work_dir)
        self.s1_preprocess = AudioPreprocessor(self.config, self.work_dir)
        self.s2_stt_ref = TranscriberAndRefSelector(self.config, self.work_dir)
        self.s3_translator = IsochronousTranslator(self.config)
        self.s4_tts = VoiceClonerTTS(self.config, self.work_dir)
        self.s5_post_mix = AudioPostProcessorAndMixer(self.config, self.work_dir)

    def run(
        self,
        input_video: str | Path,
        output_video: str | Path,
        source_lang: str = "en",
        target_lang: str = "ko",
        job_id: str = "dub_job_001",
        resume: bool = True,
    ) -> DubbingManifest:
        """전체 5단계 파이프라인 및 Stage 3<->4 Batch Ping-Pong 루프를 실행합니다."""
        if resume and self.manifest_path.exists():
            logger.info(f"기존 체크포인트 매니페스트 로드 중: {self.manifest_path}")
            manifest = DubbingManifest.load(self.manifest_path)
        else:
            manifest = DubbingManifest(
                job_id=job_id,
                source_video=str(input_video),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            manifest.save(self.manifest_path)

        # ---------------------------------------------------------------------
        # Stage 0: FFmpeg 오디오/무음 비디오 분리 (VRAM: 0 MB)
        # ---------------------------------------------------------------------
        if manifest.current_stage == "INIT":
            logger.info("=== [Stage 0] 미디어 분리 시작 ===")
            manifest = self.s0_media.demux_input_video(manifest)
            manifest.save(self.manifest_path)

        # ---------------------------------------------------------------------
        # Stage 1: Demucs 청크 음원 분리 + CPU VAD + 화자 분리 (Peak VRAM ~1.45 GB)
        # ---------------------------------------------------------------------
        if manifest.current_stage == "STAGE0_COMPLETED":
            logger.info("=== [Stage 1] 오디오 전처리 (보컬/BGM 분리 & 화자 분리) 시작 ===")
            manifest = self.s1_preprocess.run(manifest)
            manifest.save(self.manifest_path)

        # ---------------------------------------------------------------------
        # Stage 2: Faster-Whisper INT8 STT + 문장 병합 + 최적 참조 음성 추출 (Peak VRAM ~2.35 GB)
        # ---------------------------------------------------------------------
        if manifest.current_stage == "STAGE1_COMPLETED":
            logger.info("=== [Stage 2] INT8 정밀 STT & 화자별 클린 참조 음성 추출 시작 ===")
            manifest = self.s2_stt_ref.run(manifest)
            manifest.save(self.manifest_path)

        # ---------------------------------------------------------------------
        # Stage 3 & 4: 4GB VRAM 전용 "Batch Ping-Pong" 번역 <-> TTS 자가 보정 루프
        # ---------------------------------------------------------------------
        if manifest.current_stage in ("STAGE2_COMPLETED", "STAGE3_TRANSLATED"):
            logger.info("=== [Stage 3 & 4] Batch Ping-Pong 길이 제약 번역 & TTS 동기화 루프 시작 ===")
            self._run_batch_ping_pong_loop(manifest)
            manifest.current_stage = "STAGE4_SYNCED"
            manifest.save(self.manifest_path)

        # ---------------------------------------------------------------------
        # Stage 5: 타임 스트레칭 + -16 LUFS 정규화 + BGM 더킹 믹싱 & 최종 MP4 패키징 (VRAM: 0 MB)
        # ---------------------------------------------------------------------
        if manifest.current_stage == "STAGE4_SYNCED":
            logger.info("=== [Stage 5] 오디오 마스터링, BGM 더킹 믹싱 및 최종 비디오 패키징 시작 ===")
            manifest = self.s5_post_mix.run(manifest)
            manifest = self.s0_media.mux_final_video(manifest, Path(output_video))
            manifest.save(self.manifest_path)

        VRAMGuard.clear_vram(tag="Pipeline_Finished")
        logger.info(f"🎉 자동 더빙 파이프라인 완료! 최종 영상: {manifest.final_output_video_path}")
        return manifest

    def _run_batch_ping_pong_loop(self, manifest: DubbingManifest) -> None:
        """
        LLM(~2.35GB)과 TTS(~2.60GB)가 절대 동시에 4GB VRAM에 올라가지 않도록
        배치 단위로 교차 로드/언로드하며 초과 길이(R > 1.20) 문장을 자가 보정합니다.
        """
        max_retries = int(
            self.config.get("stage4_tts_and_sync", {})
            .get("sync_loop", {})
            .get("max_ping_pong_retries", 2)
        )

        # [Pass 1] LLM 단독 로드 -> 전체 문장 1차 번역 -> LLM 언로드(0GB)
        if manifest.current_stage == "STAGE2_COMPLETED":
            self.s3_translator.translate_all_batch(manifest)
            manifest.save(self.manifest_path)

        # [Pass 2] TTS 단독 로드 -> 전체 문장 1차 음성 합성 및 길이 비율(R) 평가 -> TTS 언로드(0GB)
        overlong_segments = self.s4_tts.synthesize_batch_and_evaluate(manifest)
        manifest.save(self.manifest_path)

        # [Pass 3] 초과 세그먼트(R > 1.20)가 있을 경우에만 LLM <-> TTS 교차 스왑 (최대 2회)
        retry_round = 0
        while overlong_segments and retry_round < max_retries:
            retry_round += 1
            logger.info(
                f"🏓 [Batch Ping-Pong Round {retry_round}/{max_retries}] "
                f"발화 시간 초과 세그먼트 {len(overlong_segments)}개 일괄 축약 재번역 및 재합성 수행..."
            )
            # 1) LLM 단독 로드 -> 초과 세그먼트만 일괄 축약 재번역 -> LLM 언로드
            self.s3_translator.shorten_overlong_batch(manifest, overlong_segments)
            manifest.save(self.manifest_path)

            # 2) TTS 단독 로드 -> 축약된 세그먼트만 음성 재합성 및 재평가 -> TTS 언로드
            overlong_segments = self.s4_tts.synthesize_batch_and_evaluate(
                manifest, target_segments=overlong_segments
            )
            manifest.save(self.manifest_path)

        if overlong_segments:
            logger.info(
                f"[Ping-Pong 종료] {len(overlong_segments)}개 세그먼트는 Stage 5에서 최대 배속(1.25x) 타임 스트레칭으로 보정됩니다."
            )
