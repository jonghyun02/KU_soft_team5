"""
Stage 4: 실제 교차 언어 음성 복제(Cross-Lingual Voice Cloning) TTS 합성 및 길이 비율 판별기 (v3.0).

지원 엔진 (`stage4_tts_and_sync.tts.engine`):
  - `gpt_sovits_v2`         : 공식 GPT-SoVITS v2 (HTTP api_v2.py 또는 in-process TTS_infer_pack, Top-3 멀티 레퍼런스 지원)
  - `cosyvoice2`            : FunAudioLLM CosyVoice2-0.5B (`inference_cross_lingual`, EN->KO 최상급 음색/발음)
  - `xtts_v2`               : Coqui XTTS-v2 (FP16 ~2.1GB VRAM, 4GB GPU 친화적, 멀티 레퍼런스 네이티브 지원)
  - `chatterbox_multilingual`: Resemble AI Chatterbox Multilingual (`language_id="ko"`)

선택적 Stage 4-B (`stage4_tts_and_sync.rvc_refiner`):
  - 실제 RVC v2 모델 파일(`.pth`)과 `rvc_python` 패키지가 모두 존재하고 `enabled: true`일 때만 동작합니다.
  - 실제 모델이 없을 때는 가짜 STFT 필터나 파일 복사를 수행하지 않고 Stage 4-A의 실제 음성 복제 출력을 그대로 사용합니다.

버그 수정:
  - 기존 edge-tts(InJoonNeural) + STFT EQ 필터 및 220Hz 사인파 더미 생성 코드 완전 제거.
  - Batch Ping-Pong 재번역 후 재합성 시 시도 번호(`try{attempt}`)별 파일명을 사용해 기존 WAV가 재사용되던 캐시 버그 해결.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.schema import DubbingManifest, DubbingSegment
from src.stages.tts_backends import BaseVoiceCloningTTSBackend, create_tts_backend
from src.utils.audio_metrics import trim_and_measure_wav
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


class VoiceClonerTTS:
    """
    실제 오픈소스 음성 복제 TTS 백엔드(GPT-SoVITS v2 / CosyVoice2 / XTTS-v2 / Chatterbox)를
    단독 로드하여 일괄 합성하고, 발화 길이 비율(R = T_tts / T_allow)을 판별하는 Stage 4 모듈.
    """

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage4_tts_and_sync", {})
        self.tts_cfg = self.cfg.get("tts", {})
        self.rvc_cfg = self.cfg.get("rvc_refiner", {})
        self.sync_cfg = self.cfg.get("sync_loop", {})
        self.min_ratio = float(self.sync_cfg.get("min_acceptable_ratio", 0.85))
        self.max_ratio = float(self.sync_cfg.get("max_acceptable_ratio", 1.20))
        self.work_dir = work_dir

    def synthesize_batch_and_evaluate(
        self,
        manifest: DubbingManifest,
        target_segments: List[DubbingSegment] | None = None,
    ) -> List[DubbingSegment]:
        """
        1) [Stage 4-A] 실제 TTS 백엔드 단독 로드 -> 전체(또는 초과) 세그먼트 일괄 음성 합성 -> 즉시 VRAM 해제
        2) [Stage 4-B] (선택) 실제 RVC v2 가중치가 존재하는 경우에만 성대 음색 보정 -> 즉시 VRAM 해제
        3) [Stage 4-C] 앞뒤 무음 트리밍 및 발화 길이 비율(R = T_tts / T_allow) 평가 후 초과 큐 반환
        """
        segments_to_run = target_segments if target_segments is not None else manifest.segments
        if not segments_to_run:
            return []

        tts_dir = self.work_dir / "temp" / "s4_tts"
        tts_dir.mkdir(parents=True, exist_ok=True)

        engine_name = str(self.tts_cfg.get("engine", "gpt_sovits_v2"))
        max_budget_mb = float(self.tts_cfg.get("vram_budget_mb", 3200.0))

        # ---------------------------------------------------------------------
        # Stage 4-A: 실제 음성 복제 TTS 엔진 단독 로드 및 일괄 합성
        # ---------------------------------------------------------------------
        backend: Optional[BaseVoiceCloningTTSBackend] = None
        with VRAMGuard.stage_context(f"Stage4A_TTS_{engine_name}", max_budget_mb=max_budget_mb):
            backend = create_tts_backend(self.tts_cfg)
            backend.load()
            try:
                for seg in segments_to_run:
                    spk_profile = manifest.speakers.get(seg.speaker_id)
                    ref_wav = spk_profile.reference_audio_path if spk_profile else None
                    ref_text = (spk_profile.reference_text or "") if spk_profile else ""
                    multi_refs = (
                        list(spk_profile.multi_reference_audio_paths)
                        if (spk_profile and spk_profile.multi_reference_audio_paths)
                        else ([ref_wav] if ref_wav else [])
                    )

                    if not ref_wav or not Path(ref_wav).exists():
                        raise FileNotFoundError(
                            f"[Stage 4-A] Seg #{seg.segment_id} ({seg.speaker_id})의 참조 음성 파일이 없습니다: {ref_wav}. "
                            "Stage 2 AutoRefSelector가 정상 완료되었는지 확인하세요."
                        )

                    seg.tts_attempts += 1
                    # Ping-Pong 재시도마다 새 파일명을 사용하여 이전 WAV 캐시 충돌 방지
                    raw_wav_path = tts_dir / f"seg_{seg.segment_id:04d}_try{seg.tts_attempts}_raw.wav"

                    logger.info(
                        f"[Stage 4-A | {backend.engine_name}] Seg #{seg.segment_id} "
                        f"(시도 #{seg.tts_attempts}, refs={len(multi_refs)}) 합성 중: \"{seg.translated_text}\""
                    )
                    backend.synthesize(
                        text=seg.translated_text,
                        target_lang=manifest.target_lang,
                        ref_wav_path=ref_wav,
                        multi_ref_wav_paths=multi_refs,
                        ref_text=ref_text,
                        source_lang=manifest.source_lang,
                        out_wav_path=raw_wav_path,
                    )
                    seg.raw_tts_path = str(raw_wav_path)
                    seg.rvc_refined_tts_path = None
            finally:
                if backend is not None:
                    backend.unload()

        # ---------------------------------------------------------------------
        # Stage 4-B: (선택) 실제 RVC v2 가중치가 있을 때만 성대 음색 보정
        # ---------------------------------------------------------------------
        if bool(self.rvc_cfg.get("enabled", False)):
            self._run_rvc_v2_timbre_refinement_batch(manifest, segments_to_run, tts_dir)

        # ---------------------------------------------------------------------
        # Stage 4-C: 앞뒤 무음 트리밍 및 발화 길이 비율(R = T_tts / T_allow) 전수 평가 (CPU)
        # ---------------------------------------------------------------------
        overlong_queue: List[DubbingSegment] = []
        for seg in segments_to_run:
            active_wav_path = Path(seg.rvc_refined_tts_path or seg.raw_tts_path or "")
            if not active_wav_path.exists():
                logger.error(f"[Stage 4-C] Seg #{seg.segment_id} 합성 WAV를 찾을 수 없습니다: {active_wav_path}")
                continue

            tts_dur, _, _ = trim_and_measure_wav(active_wav_path)
            seg.raw_tts_path = str(active_wav_path)
            seg.raw_tts_duration_sec = tts_dur
            seg.duration_ratio = round(
                tts_dur / max(seg.allowed_duration_sec, 0.2), 3
            )

            if seg.duration_ratio > self.max_ratio:
                seg.needs_retranslation = True
                overlong_queue.append(seg)
                logger.warning(
                    f"[Stage 4 | 길이 초과] Seg #{seg.segment_id}: "
                    f"T_tts={tts_dur:.2f}s / T_allow={seg.allowed_duration_sec:.2f}s "
                    f"(R={seg.duration_ratio:.2f} > {self.max_ratio}) -> Ping-Pong 재번역 큐 등록"
                )
            else:
                seg.needs_retranslation = False
                logger.info(
                    f"[Stage 4 | 길이 통과] Seg #{seg.segment_id}: "
                    f"T_tts={tts_dur:.2f}s / T_allow={seg.allowed_duration_sec:.2f}s "
                    f"(R={seg.duration_ratio:.2f})"
                )

        return overlong_queue

    def _run_rvc_v2_timbre_refinement_batch(
        self,
        manifest: DubbingManifest,
        segments_to_run: List[DubbingSegment],
        tts_dir: Path,
    ) -> None:
        """
        [Stage 4-B: 실제 RVC v2 추론 (선택 사항)]
        실제 RVC 모델(.pth)과 `rvc_python` 패키지가 모두 준비된 경우에만 실행합니다.
        가중치나 패키지가 없으면 가짜 복사 대신 건너뛰고 Stage 4-A의 실제 음성 복제 출력을 유지합니다.
        """
        default_model = str(self.rvc_cfg.get("model_path", "models/speaker_rvc_v2_fp16.pth"))
        default_index = str(self.rvc_cfg.get("index_path", "models/speaker_rvc_v2.index"))

        has_any_model = Path(default_model).exists() or any(
            (manifest.speakers.get(seg.speaker_id) and manifest.speakers[seg.speaker_id].rvc_model_path
             and Path(manifest.speakers[seg.speaker_id].rvc_model_path or "").exists())
            for seg in segments_to_run
        )
        if not has_any_model:
            logger.info(
                f"[Stage 4-B] RVC v2 모델 파일({default_model})이 없어 RVC 후처리를 건너뜁니다 "
                "(Stage 4-A 실제 음성 복제 출력을 그대로 사용)."
            )
            return

        try:
            from rvc_python.infer import RVCInference  # type: ignore
        except ImportError:
            logger.warning(
                "[Stage 4-B] `rvc-python` 패키지가 설치되어 있지 않아 RVC 후처리를 건너뜁니다. "
                "(사용 시 `pip install rvc-python` 설치 필요)"
            )
            return

        device = str(self.rvc_cfg.get("device", "cuda:0"))
        f0_method = str(self.rvc_cfg.get("f0_method", "rmvpe"))
        index_rate = float(self.rvc_cfg.get("index_rate", 0.75))
        protect = float(self.rvc_cfg.get("protect_voiceless", 0.33))

        with VRAMGuard.stage_context("Stage4B_RVC_v2_Timbre_Refiner", max_budget_mb=1600.0):
            rvc = RVCInference(device=device)
            rvc.set_params(
                f0method=f0_method,
                index_rate=index_rate,
                protect=protect,
            )
            loaded_model_path: Optional[str] = None
            try:
                for seg in segments_to_run:
                    if not seg.raw_tts_path or not Path(seg.raw_tts_path).exists():
                        continue
                    spk_profile = manifest.speakers.get(seg.speaker_id)
                    spk_model = (
                        spk_profile.rvc_model_path
                        if (spk_profile and spk_profile.rvc_model_path and Path(spk_profile.rvc_model_path).exists())
                        else default_model
                    )
                    if not Path(spk_model).exists():
                        continue

                    if loaded_model_path != spk_model:
                        spk_index = (
                            spk_profile.rvc_index_path
                            if (spk_profile and spk_profile.rvc_index_path and Path(spk_profile.rvc_index_path).exists())
                            else (default_index if Path(default_index).exists() else "")
                        )
                        rvc.load_model(spk_model, index_path=spk_index if spk_index else None)
                        loaded_model_path = spk_model

                    rvc_out_path = tts_dir / f"seg_{seg.segment_id:04d}_try{seg.tts_attempts}_rvc.wav"
                    rvc.infer_file(str(seg.raw_tts_path), str(rvc_out_path))
                    seg.rvc_refined_tts_path = str(rvc_out_path)
            finally:
                VRAMGuard.unload_model(rvc, tag="Stage4B RVC v2 Unload")
