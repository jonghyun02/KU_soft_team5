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

    """4GB VRAM 예산 내에서 Stage 0~5 순차 실행 및 Batch Ping-Pong 자가 보정 루프를 조율하는 오케스트레이터입니다."""
    def __init__(self, config_path: str | Path, work_dir: str | Path = "workspace") -> None:
        """YAML 설정을 로드하고 작업 디렉터리 및 Stage 0~5 프로세서 인스턴스를 초기화합니다."""
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = yaml.safe_load(
            self.config_path.read_text(encoding="utf-8")
        )
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.work_dir / "dubbing_manifest.json"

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
        """체크포인트 상태에 따라 Stage 0부터 최종 비디오 패키징까지 순차 실행하거나 중단 지점부터 재개합니다."""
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

        if manifest.current_stage == "INIT":
            logger.info("=== [Stage 0] 미디어 분리 시작 ===")
            manifest = self.s0_media.demux_input_video(manifest)
            manifest.save(self.manifest_path)

        if manifest.current_stage == "STAGE0_COMPLETED":
            logger.info("=== [Stage 1] 오디오 전처리 (보컬/BGM 분리 & 화자 분리) 시작 ===")
            manifest = self.s1_preprocess.run(manifest)
            manifest.save(self.manifest_path)

        if manifest.current_stage == "STAGE1_COMPLETED":
            logger.info("=== [Stage 2] INT8 정밀 STT & 화자별 클린 참조 음성 추출 시작 ===")
            manifest = self.s2_stt_ref.run(manifest)
            manifest.save(self.manifest_path)

        if manifest.current_stage in ("STAGE2_COMPLETED", "STAGE3_TRANSLATED"):
            logger.info("=== [Stage 3 & 4] Batch Ping-Pong 길이 제약 번역 & TTS 동기화 루프 시작 ===")
            self._run_batch_ping_pong_loop(manifest)
            manifest.current_stage = "STAGE4_SYNCED"
            manifest.save(self.manifest_path)

        if manifest.current_stage == "STAGE4_SYNCED":
            logger.info("=== [Stage 5-A] 오디오 마스터링 및 BGM 더킹 믹싱 시작 ===")
            manifest = self.s5_post_mix.run(manifest)
            manifest.save(self.manifest_path)

        if manifest.current_stage == "STAGE5_COMPLETED":
            logger.info("=== [Stage 5-B] 최종 더빙 비디오 무손실 Muxing 패키징 시작 ===")
            manifest = self.s0_media.mux_final_video(manifest, Path(output_video))
            manifest.save(self.manifest_path)

        VRAMGuard.clear_vram(tag="Pipeline_Finished")
        logger.info(f"🎉 자동 더빙 파이프라인 완료! 최종 영상: {manifest.final_output_video_path}")
        return manifest

    def _run_batch_ping_pong_loop(self, manifest: DubbingManifest) -> None:
        """LLM과 TTS의 동시 적재를 피하기 위해 배치 단위로 모델을 교차 스왑하며 길이 초과 문장을 축약 재합성합니다."""
        max_retries = int(
            self.config.get("stage4_tts_and_sync", {})
            .get("sync_loop", {})
            .get("max_ping_pong_retries", 2)
        )

        if manifest.current_stage == "STAGE2_COMPLETED":
            self.s3_translator.translate_all_batch(manifest)
            manifest.save(self.manifest_path)

        overlong_segments = self.s4_tts.synthesize_batch_and_evaluate(manifest)
        manifest.save(self.manifest_path)

        retry_round = 0
        while overlong_segments and retry_round < max_retries:
            retry_round += 1
            logger.info(
                f"🏓 [Batch Ping-Pong Round {retry_round}/{max_retries}] "
                f"발화 시간 초과 세그먼트 {len(overlong_segments)}개 일괄 축약 재번역 및 재합성 수행..."
            )
            self.s3_translator.shorten_overlong_batch(manifest, overlong_segments)
            manifest.save(self.manifest_path)

            overlong_segments = self.s4_tts.synthesize_batch_and_evaluate(
                manifest, target_segments=overlong_segments
            )
            manifest.save(self.manifest_path)

        if overlong_segments:
            logger.info(
                f"[Ping-Pong 종료] {len(overlong_segments)}개 세그먼트는 Stage 5에서 최대 배속(1.25x) 타임 스트레칭으로 보정됩니다."
            )
