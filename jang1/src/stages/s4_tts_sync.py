"""
Stage 4: GPT-SoVITS v2 (FP16 추론 모드) 기반 원화자 음색 복제 및 길이 비율 판별기.
- 4GB VRAM 환경에서 LLM이 완전히 내려간 뒤 단독 로드 [Peak VRAM ~2.60GB]
- 전체(또는 재시도 큐) 세그먼트를 일괄 합성한 후 앞뒤 무음을 트리밍하고 길이 비율 R = T_tts / T_allow 계산
- R > 1.20 인 초과 세그먼트 목록을 반환하여 Batch Ping-Pong 오케스트레이터가 Stage 3과 스왑하도록 지원합니다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import trim_and_measure_wav
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


class VoiceClonerTTS:
    """GPT-SoVITS v2 FP16 일괄 음성 합성 및 발화 시간 초과 세그먼트 판별 모듈."""

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage4_tts_and_sync", {})
        self.tts_cfg = self.cfg.get("tts", {})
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
        지정된 세그먼트 리스트(기본: 전체 세그먼트)에 대해 TTS 모델을 단독 로드하여 일괄 합성하고,
        즉시 TTS 모델을 언로드한 뒤 허용 시간을 초과한(R > 1.20) 세그먼트 리스트를 반환합니다.
        """
        segments_to_run = target_segments if target_segments is not None else manifest.segments
        if not segments_to_run:
            return []

        tts_dir = self.work_dir / "temp" / "s4_tts"
        tts_dir.mkdir(parents=True, exist_ok=True)

        overlong_queue: List[DubbingSegment] = []

        with VRAMGuard.stage_context("Stage4_GPT_SoVITS_FP16_Batch", max_budget_mb=2900.0):
            tts_engine = self._load_gpt_sovits_fp16()
            try:
                for seg in segments_to_run:
                    spk_profile = manifest.speakers.get(seg.speaker_id)
                    ref_wav = spk_profile.reference_audio_path if spk_profile else None
                    ref_text = spk_profile.reference_text if spk_profile else ""

                    raw_wav_path = tts_dir / f"seg_{seg.segment_id:04d}_raw.wav"
                    seg.tts_attempts += 1

                    # GPT-SoVITS v2 추론 호출
                    self._infer_single_utterance(
                        tts_engine=tts_engine,
                        text=seg.translated_text,
                        target_lang=manifest.target_lang,
                        ref_wav_path=ref_wav,
                        ref_text=ref_text,
                        source_lang=manifest.source_lang,
                        out_wav_path=raw_wav_path,
                    )

                    # 앞뒤 무음 트리밍 및 실제 TTS 발화 시간(T_tts) 정밀 측정
                    tts_dur, _, _ = trim_and_measure_wav(raw_wav_path)
                    seg.raw_tts_path = str(raw_wav_path)
                    seg.raw_tts_duration_sec = tts_dur
                    seg.duration_ratio = round(
                        tts_dur / max(seg.allowed_duration_sec, 0.2), 3
                    )

                    if seg.duration_ratio > self.max_ratio:
                        seg.needs_retranslation = True
                        overlong_queue.append(seg)
                        logger.warning(
                            f"[Stage 4 | 길이 초과] Seg #{seg.segment_id}: "
                            f"T_tts={tts_dur}s / T_allow={seg.allowed_duration_sec}s "
                            f"(R={seg.duration_ratio:.2f} > {self.max_ratio}) -> 재번역 큐 등록"
                        )
                    else:
                        seg.needs_retranslation = False
                        logger.info(
                            f"[Stage 4 | 길이 통과] Seg #{seg.segment_id}: "
                            f"T_tts={tts_dur}s / T_allow={seg.allowed_duration_sec}s "
                            f"(R={seg.duration_ratio:.2f})"
                        )
            finally:
                VRAMGuard.unload_model(tts_engine, tag="GPT-SoVITS v2 FP16 Unload")

        return overlong_queue

    def _load_gpt_sovits_fp16(self) -> Any:
        """
        Colab T4에서 파인튜닝된 가중치(또는 기본 Zero-shot 프리트레인 가중치)를
        is_half=True (FP16) 모드로 로드합니다 (~2.2~2.6GB VRAM).
        """
        gpt_ckpt = self.tts_cfg.get("gpt_weights_path", "models/speaker_gpt_fp16.ckpt")
        sovits_pth = self.tts_cfg.get("sovits_weights_path", "models/speaker_sovits_fp16.pth")
        is_half = bool(self.tts_cfg.get("is_half", True))

        logger.info(
            f"[Stage 4] GPT-SoVITS v2 로드 중 (is_half={is_half}, gpt={gpt_ckpt}, sovits={sovits_pth})"
        )
        # 실제 연동 시 GPT_SoVITS.inference_webui 또는 로컬 파이썬 모듈 인스턴스 반환
        return {"engine": "gpt_sovits_v2", "is_half": is_half, "gpt": gpt_ckpt, "sovits": sovits_pth}

    def _infer_single_utterance(
        self,
        tts_engine: Any,
        text: str,
        target_lang: str,
        ref_wav_path: str | None,
        ref_text: str | None,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        """
        화자 참조 음성(ref_wav_path)과 번역 텍스트(text)를 입력받아 더빙 음성을 생성합니다.
        """
        # GPT-SoVITS v2 API / CLI / Python SDK 연동 포인트
        if out_wav_path.exists():
            return
        try:
            import numpy as np
            import soundfile as sf

            # 스켈레톤 기본 동작: 예상 발화 길이(글자 수 / 초당 음절 수)만큼의 더미 파형 생성 (엔드투엔드 파이프라인 테스트용)
            est_sec = max(1.0, len(text.replace(" ", "")) / 5.0)
            sr = 24000
            t = np.linspace(0, est_sec, int(sr * est_sec), endpoint=False, dtype=np.float32)
            synth = 0.15 * np.sin(2 * np.pi * 220.0 * t)
            sf.write(str(out_wav_path), synth, sr)
        except Exception as e:
            logger.error(f"TTS 오디오 파일 생성 실패: {e}")
