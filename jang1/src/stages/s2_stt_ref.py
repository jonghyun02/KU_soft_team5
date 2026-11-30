"""
Stage 2: Faster-Whisper INT8 정밀 STT, 완결 문장 병합기(Sentence Merger),
그리고 화자별 최적 참조 음성 자동 선택기(AutoRefSelector).
- Faster-Whisper (large-v3-turbo, compute_type="int8_float16") -> Peak VRAM ~2.35GB -> 완료 후 즉시 언로드
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import estimate_snr_db
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    import soundfile as sf
    from faster_whisper import WhisperModel
except ImportError:
    sf = None  # type: ignore
    WhisperModel = None  # type: ignore


class TranscriberAndRefSelector:
    """4GB VRAM에 맞춘 INT8 양자화 STT 전사 및 원화자 클린 참조 음성 추출 모듈."""

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage2_stt_and_ref", {})
        self.syllable_rates = (
            config.get("stage3_translator", {}).get("syllable_rate_per_sec", {"ko": 5.0, "en": 2.8})
        )
        self.work_dir = work_dir

    def run(self, manifest: DubbingManifest) -> DubbingManifest:
        vocals_path = Path(manifest.vocals_audio_path)

        # 1. Faster-Whisper INT8 로드 및 전사 (Peak VRAM ~2.35GB -> 완료 즉시 VRAM 0GB)
        with VRAMGuard.stage_context("Stage2_FasterWhisper_INT8", max_budget_mb=2600.0):
            raw_segments = self._transcribe_int8(vocals_path, manifest.source_lang)

        # 2. 문장 단위 병합 및 발화 시간 예산(T_allow) + 목표 글자 수(target_char_budget) 산출 (CPU)
        manifest.segments = self._merge_sentences_and_budget(
            raw_segments, target_lang=manifest.target_lang
        )

        # 3. 화자별 최적 참조 음성(4~9초, 최고 SNR) 자동 선택 및 WAV 저장 (CPU)
        self._select_best_reference_audio(manifest, vocals_path)

        manifest.current_stage = "STAGE2_COMPLETED"
        return manifest

    def _transcribe_int8(self, vocals_path: Path, source_lang: str) -> List[Dict[str, Any]]:
        stt_cfg = self.cfg.get("stt", {})
        model_size = stt_cfg.get("model_size", "large-v3-turbo")
        device = stt_cfg.get("device", "cuda")
        compute_type = stt_cfg.get("compute_type", "int8_float16")
        beam_size = int(stt_cfg.get("beam_size", 3))

        if WhisperModel is None:
            raise ImportError("faster-whisper 패키지가 설치되어 있지 않습니다.")

        logger.info(
            f"[Stage 2] Faster-Whisper 로드 중 (model={model_size}, compute_type={compute_type})"
        )
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        VRAMGuard.log_vram("Faster-Whisper Loaded")

        segments_gen, info = model.transcribe(
            str(vocals_path),
            language=source_lang,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=True,
        )

        raw_list: List[Dict[str, Any]] = []
        for seg in segments_gen:
            raw_list.append(
                {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg.text.strip(),
                    "speaker_id": "SPEAKER_00",
                }
            )

        # 전사 완료 즉시 모델 언로드하여 VRAM 0GB 복원
        VRAMGuard.unload_model(model, tag="Faster-Whisper Unload")
        return raw_list

    def _merge_sentences_and_budget(
        self, raw_segments: List[Dict[str, Any]], target_lang: str
    ) -> List[DubbingSegment]:
        """
        짧게 끊어진 STT 조각을 완결된 문장으로 병합하고,
        뒤따르는 여백(trailing_gap)의 50%(최대 0.6초)를 더해 허용 발화 시간(T_allow)과
        목표 음절 수(target_char_budget)를 계산합니다.
        """
        merger_cfg = self.cfg.get("sentence_merger", {})
        max_pause = float(merger_cfg.get("max_pause_gap_sec", 0.75))
        max_dur = float(merger_cfg.get("max_segment_duration_sec", 12.0))
        buf_ratio = float(merger_cfg.get("trailing_buffer_ratio", 0.5))
        max_buf = float(merger_cfg.get("max_trailing_buffer_sec", 0.6))
        rate = float(self.syllable_rates.get(target_lang, 5.0))

        if not raw_segments:
            return []

        merged: List[Dict[str, Any]] = []
        curr = dict(raw_segments[0])

        for nxt in raw_segments[1:]:
            gap = nxt["start"] - curr["end"]
            combined_dur = nxt["end"] - curr["start"]
            ends_with_punct = curr["text"].endswith((".", "?", "!", "。"))

            if (not ends_with_punct and gap < max_pause) and combined_dur <= max_dur:
                curr["end"] = nxt["end"]
                curr["text"] = f"{curr['text']} {nxt['text']}".strip()
            else:
                merged.append(curr)
                curr = dict(nxt)
        merged.append(curr)

        dub_segments: List[DubbingSegment] = []
        for idx, item in enumerate(merged):
            orig_dur = round(item["end"] - item["start"], 3)
            if idx + 1 < len(merged):
                trailing_gap = round(max(0.0, merged[idx + 1]["start"] - item["end"]), 3)
            else:
                trailing_gap = 1.0

            extra_buf = min(trailing_gap * buf_ratio, max_buf)
            allowed_dur = round(orig_dur + extra_buf, 3)
            target_budget = max(4, int(round(allowed_dur * rate)))

            dub_segments.append(
                DubbingSegment(
                    segment_id=idx + 1,
                    speaker_id=item["speaker_id"],
                    start_sec=item["start"],
                    end_sec=item["end"],
                    orig_duration_sec=orig_dur,
                    trailing_gap_sec=trailing_gap,
                    allowed_duration_sec=allowed_dur,
                    source_text=item["text"],
                    target_char_budget=target_budget,
                )
            )

        logger.info(f"[Stage 2] 총 {len(dub_segments)}개 완결 문장 세그먼트 구성 완료.")
        return dub_segments

    def _select_best_reference_audio(self, manifest: DubbingManifest, vocals_path: Path) -> None:
        """
        사람의 개입 없이 각 화자의 발화 구간 중 4~9초 길이 + 최고 SNR(신호 대 잡음비) 클립을
        자동 추출하여 Zero-shot TTS의 참조 음성(ref_SPEAKER_XX.wav)으로 저장합니다.
        """
        if sf is None or not vocals_path.exists():
            return

        ref_cfg = self.cfg.get("auto_ref_selector", {})
        min_dur = float(ref_cfg.get("min_duration_sec", 4.0))
        max_dur = float(ref_cfg.get("max_duration_sec", 9.0))

        audio, sr = sf.read(str(vocals_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        ref_dir = self.work_dir / "temp" / "s2_refs"
        ref_dir.mkdir(parents=True, exist_ok=True)

        for spk_id, profile in manifest.speakers.items():
            best_score = -999.0
            best_seg: DubbingSegment | None = None
            best_clip: np.ndarray | None = None

            spk_segments = [s for s in manifest.segments if s.speaker_id == spk_id]
            for seg in spk_segments:
                if not (min_dur <= seg.orig_duration_sec <= max_dur):
                    continue
                s_idx = int(seg.start_sec * sr)
                e_idx = int(seg.end_sec * sr)
                clip = audio[s_idx:e_idx]
                snr = estimate_snr_db(clip, sr=sr)
                if snr > best_score:
                    best_score = snr
                    best_seg = seg
                    best_clip = clip

            # 만약 4~9초 사이에 딱 맞는 단일 세그먼트가 없으면 가장 긴 세그먼트를 폴백으로 선택
            if best_seg is None and spk_segments:
                best_seg = max(spk_segments, key=lambda s: s.orig_duration_sec)
                s_idx = int(best_seg.start_sec * sr)
                e_idx = min(len(audio), int((best_seg.start_sec + max_dur) * sr))
                best_clip = audio[s_idx:e_idx]
                best_score = estimate_snr_db(best_clip, sr=sr)

            if best_seg is not None and best_clip is not None:
                ref_wav_path = ref_dir / f"ref_{spk_id}.wav"
                sf.write(str(ref_wav_path), best_clip, sr)
                profile.reference_audio_path = str(ref_wav_path)
                profile.reference_text = best_seg.source_text
                profile.reference_duration_sec = round(len(best_clip) / float(sr), 2)
                profile.snr_db = best_score
                logger.info(
                    f"[Stage 2 | AutoRefSelector] {spk_id} 최적 참조 음성 추출 완료: "
                    f"{ref_wav_path.name} ({profile.reference_duration_sec}s, SNR={best_score}dB)"
                )
