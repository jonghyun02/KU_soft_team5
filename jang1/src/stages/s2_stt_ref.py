"""
Stage 2: Faster-Whisper INT8 정밀 STT, 완결 문장 병합기(Sentence Merger),
그리고 화자별 멀티 레퍼런스 & 무손실 원본(raw_44k.wav) 우선 참조 음성 자동 선택기(AutoRefSelector v2.1).
- Faster-Whisper (large-v3-turbo, compute_type="int8_float16") -> Peak VRAM ~2.35GB -> 완료 후 즉시 언로드
- [v2.1 음색 개선]:
  1) Demucs를 거친 보컬(vocals.wav)은 고주파 배음과 성대 마찰음이 살짝 깎이므로,
     BGM 간섭이 거의 없는 구간(SIR >= 22dB)은 무손실 원본 오디오(raw_44k.wav)에서 직접 참조 음성을 추출합니다.
  2) 단일 참조 음성(1개) 대신 화자별 상위 K개(기본 3개)의 클린 평서문 발화를 추출하여
     Stage 4 GPT-SoVITS v2의 멀티 레퍼런스 화자 임베딩 평균화(Multi-Ref Speaker Embedding Averaging)를 지원합니다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    """4GB VRAM에 맞춘 INT8 양자화 STT 전사 및 원화자 멀티 클린 참조 음성 추출 모듈."""

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage2_stt_and_ref", {})
        self.syllable_rates = (
            config.get("stage3_translator", {}).get("syllable_rate_per_sec", {"ko": 4.9, "en": 2.8})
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

        # 3. [v2.1] 화자별 Top-K 멀티 레퍼런스(4~9초, 무손실 raw_44k 우선, 최고 SNR) 자동 선택 및 WAV 저장 (CPU)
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

        import librosa

        audio_np, orig_sr = sf.read(str(vocals_path), dtype="float32")
        if audio_np.ndim > 1:
            audio_np = np.mean(audio_np, axis=1)
        audio_16k = (
            librosa.resample(audio_np, orig_sr=orig_sr, target_sr=16000)
            if orig_sr != 16000
            else audio_np
        )

        segments_gen, info = model.transcribe(
            audio_16k,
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
        rate = float(self.syllable_rates.get(target_lang, 4.9))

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
        [v2.1 AutoRefSelector 고도화]
        1) BGM이 거의 없는 구간(SIR >= min_raw_sir_db)은 Demucs로 고음역대 배음이 깎이지 않은
           무손실 원본(raw_44k.wav)에서 직접 클립을 추출하여 원화자의 성대 선명도를 100% 보존합니다.
        2) 질문형/감탄사('?', '!')보다 평서문('.') 구간에 가산점을 부여하여 억양 왜곡을 방지합니다.
        3) 상위 K개(기본 3개)의 클린 참조 음성을 모두 저장하여 멀티 레퍼런스 화자 임베딩 평균화를 지원합니다.
        """
        if sf is None or not vocals_path.exists():
            return

        ref_cfg = self.cfg.get("auto_ref_selector", {})
        min_dur = float(ref_cfg.get("min_duration_sec", 4.0))
        max_dur = float(ref_cfg.get("max_duration_sec", 9.0))
        top_k = max(1, int(ref_cfg.get("top_k_multi_refs", 3)))
        prefer_raw = bool(ref_cfg.get("prefer_raw_unseparated_audio", True))
        min_raw_sir_db = float(ref_cfg.get("min_raw_sir_db", 22.0))

        vocals_audio, sr = sf.read(str(vocals_path), dtype="float32")
        if vocals_audio.ndim > 1:
            vocals_audio = np.mean(vocals_audio, axis=1)

        raw_audio: np.ndarray | None = None
        bgm_audio: np.ndarray | None = None
        if prefer_raw and manifest.raw_audio_44k_path and Path(manifest.raw_audio_44k_path).exists():
            raw_loaded, raw_sr = sf.read(str(manifest.raw_audio_44k_path), dtype="float32")
            if raw_sr == sr:
                raw_audio = np.mean(raw_loaded, axis=1) if raw_loaded.ndim > 1 else raw_loaded
        if prefer_raw and manifest.bgm_audio_path and Path(manifest.bgm_audio_path).exists():
            bgm_loaded, bgm_sr = sf.read(str(manifest.bgm_audio_path), dtype="float32")
            if bgm_sr == sr:
                bgm_audio = np.mean(bgm_loaded, axis=1) if bgm_loaded.ndim > 1 else bgm_loaded

        ref_dir = self.work_dir / "temp" / "s2_refs"
        ref_dir.mkdir(parents=True, exist_ok=True)

        for spk_id, profile in manifest.speakers.items():
            scored_candidates: List[Tuple[float, float, bool, DubbingSegment, np.ndarray]] = []
            spk_segments = [s for s in manifest.segments if s.speaker_id == spk_id]

            for seg in spk_segments:
                if not (min_dur <= seg.orig_duration_sec <= max_dur):
                    continue
                s_idx = int(seg.start_sec * sr)
                e_idx = int(seg.end_sec * sr)
                v_clip = vocals_audio[s_idx:e_idx]
                if len(v_clip) == 0:
                    continue

                snr = estimate_snr_db(v_clip, sr=sr)

                # 클리핑(Clipping) 구간 감점 및 평서문(Declarative) 가산점 부여
                peak_amp = float(np.max(np.abs(v_clip)))
                clip_penalty = 10.0 if peak_amp >= 0.99 else 0.0
                declarative_bonus = (
                    2.5 if not seg.source_text.endswith(("?", "!")) else -1.5
                )

                # BGM 대비 보컬 에너지 비율(SIR)이 충분히 높으면 Demucs를 거치지 않은 무손실 원본(raw_audio) 사용
                use_raw_for_seg = False
                selected_clip = v_clip
                if raw_audio is not None and bgm_audio is not None and e_idx <= len(raw_audio) and e_idx <= len(bgm_audio):
                    b_clip = bgm_audio[s_idx:e_idx]
                    v_rms = float(np.sqrt(np.mean(v_clip**2)) + 1e-8)
                    b_rms = float(np.sqrt(np.mean(b_clip**2)) + 1e-8)
                    sir_db = 20.0 * float(np.log10(v_rms / b_rms))
                    if sir_db >= min_raw_sir_db:
                        selected_clip = raw_audio[s_idx:e_idx]
                        use_raw_for_seg = True

                quality_score = snr + declarative_bonus - clip_penalty + (2.0 if use_raw_for_seg else 0.0)
                scored_candidates.append((quality_score, snr, use_raw_for_seg, seg, selected_clip))

            # 점수 내림차순 정렬 후 상위 K개(Multi-Reference) 채택
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            top_selected = scored_candidates[:top_k]

            # 만약 4~9초 사이에 딱 맞는 세그먼트가 없으면 가장 긴 세그먼트를 폴백으로 선택
            if not top_selected and spk_segments:
                best_seg = max(spk_segments, key=lambda s: s.orig_duration_sec)
                s_idx = int(best_seg.start_sec * sr)
                e_idx = min(len(vocals_audio), int((best_seg.start_sec + max_dur) * sr))
                best_clip = vocals_audio[s_idx:e_idx]
                best_snr = estimate_snr_db(best_clip, sr=sr)
                top_selected = [(best_snr, best_snr, False, best_seg, best_clip)]

            if top_selected:
                multi_paths: List[str] = []
                multi_texts: List[str] = []

                for rank_idx, (_, snr_val, is_raw, seg_obj, clip_np) in enumerate(top_selected):
                    if rank_idx == 0:
                        ref_wav_path = ref_dir / f"ref_{spk_id}.wav"
                    else:
                        ref_wav_path = ref_dir / f"ref_{spk_id}_top{rank_idx + 1}.wav"

                    sf.write(str(ref_wav_path), clip_np, sr)
                    multi_paths.append(str(ref_wav_path))
                    multi_texts.append(seg_obj.source_text)

                    if rank_idx == 0:
                        profile.reference_audio_path = str(ref_wav_path)
                        profile.reference_text = seg_obj.source_text
                        profile.reference_duration_sec = round(len(clip_np) / float(sr), 2)
                        profile.snr_db = round(snr_val, 2)
                        profile.extracted_from_raw_audio = is_raw

                profile.multi_reference_audio_paths = multi_paths
                profile.multi_reference_texts = multi_texts

                logger.info(
                    f"[Stage 2 | AutoRefSelector v2.1] {spk_id} 최적 멀티 참조 음성 {len(multi_paths)}개 추출 완료 "
                    f"(대표: {Path(multi_paths[0]).name}, {profile.reference_duration_sec}s, "
                    f"SNR={profile.snr_db}dB, 무손실원본추출={profile.extracted_from_raw_audio})"
                )
