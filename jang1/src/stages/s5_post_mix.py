from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.schema import DubbingManifest
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    import soundfile as sf
    import pyrubberband as pyrb
    import pyloudnorm as pyln
except ImportError:
    sf = None
    pyrb = None
    pyln = None


class AudioPostProcessorAndMixer:

    """피치 유지 타임 스트레칭, 중첩 방지 타임라인 배치, -16 LUFS 정규화 및 BGM 더킹 믹싱을 수행하는 마스터링 클래스입니다."""
    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        """샘플레이트, 목표 라우드니스, 트루 피크 상한, 크로스페이드 및 배속 제한 설정을 초기화합니다."""
        self.cfg = config.get("stage5_post_mix", {})
        self.sync_cfg = config.get("stage4_tts_and_sync", {}).get("sync_loop", {})
        self.sr_master = int(
            config.get("stage0_media", {}).get("sample_rate_high", 44100)
        )
        self.target_lufs = float(self.cfg.get("target_lufs", -16.0))
        self.true_peak_dbtp = float(self.cfg.get("true_peak_dbtp", -1.5))
        self.crossfade_ms = float(self.cfg.get("crossfade_ms", 15.0))
        self.hard_cap_speed = float(self.sync_cfg.get("hard_cap_max_speed", 1.25))
        self.min_acceptable_ratio = float(self.sync_cfg.get("min_acceptable_ratio", 0.85))
        self.work_dir = work_dir

    @staticmethod
    def _smooth_asymmetric_envelope(
        raw_env: np.ndarray, sr: int, attack_ms: float, release_ms: float
    ) -> np.ndarray:
        """Attack과 Release 시정수를 분리 반영하여 BGM 사이드체인 더킹 게인 엔벨로프를 부드럽게 스무딩합니다."""
        if len(raw_env) == 0:
            return raw_env
        attack_samples = max(1, int((attack_ms / 1000.0) * sr))
        release_samples = max(1, int((release_ms / 1000.0) * sr))
        alpha_att = float(np.exp(-1.0 / attack_samples))
        alpha_rel = float(np.exp(-1.0 / release_samples))

        out = raw_env.astype(np.float32, copy=True)
        att_kernel = np.linspace(0.0, 1.0, attack_samples, dtype=np.float32)
        att_kernel /= max(1e-8, float(np.sum(att_kernel)))
        rel_kernel = np.linspace(1.0, 0.0, release_samples, dtype=np.float32)
        rel_kernel /= max(1e-8, float(np.sum(rel_kernel)))

        env_att = np.convolve(out, att_kernel, mode="same")
        env_rel = np.convolve(out, rel_kernel, mode="same")
        smoothed = np.where(raw_env < 0.999, np.minimum(env_att, env_rel), env_rel)
        _ = (alpha_att, alpha_rel)
        return np.clip(smoothed, float(np.min(raw_env)), 1.0).astype(np.float32)

    @staticmethod
    def _apply_peak_limiter(audio: np.ndarray, ceiling_dbtp: float = -1.5) -> np.ndarray:
        """지정된 True-Peak(dBTP) 상한을 초과하는 신호에 tanh 소프트 리미팅을 적용해 클리핑을 방지합니다."""
        ceiling = float(10.0 ** (ceiling_dbtp / 20.0))
        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if peak <= ceiling or peak <= 1e-8:
            return audio
        threshold = ceiling * 0.90
        mag = np.abs(audio)
        over = np.maximum(0.0, mag - threshold)
        headroom = max(1e-6, ceiling - threshold)
        compressed_mag = np.where(
            mag > threshold,
            threshold + headroom * np.tanh(over / headroom),
            mag,
        )
        return (np.sign(audio) * np.minimum(ceiling, compressed_mag)).astype(np.float32)

    def run(self, manifest: DubbingManifest) -> DubbingManifest:
        """세그먼트별 배속 보정 및 슬롯 정렬, 보컬 -16 LUFS 정규화, BGM -6dB 더킹 합성을 거쳐 마스터 WAV를 생성합니다."""
        VRAMGuard.clear_vram(tag="Stage5_CPU_Mastering_Start")
        s5_dir = self.work_dir / "temp" / "s5_post_mix"
        s5_dir.mkdir(parents=True, exist_ok=True)

        if sf is None:
            raise ImportError("soundfile 패키지가 필요합니다.")

        bgm_audio, bgm_sr = sf.read(str(manifest.bgm_audio_path), dtype="float32")
        if bgm_audio.ndim == 1:
            bgm_audio = np.column_stack([bgm_audio, bgm_audio])
        total_samples = len(bgm_audio)
        total_timeline_sec = total_samples / float(bgm_sr)

        dub_vocal_canvas = np.zeros((total_samples, 2), dtype=np.float32)
        ducking_envelope = np.ones(total_samples, dtype=np.float32)

        duck_cfg = self.cfg.get("bgm_ducking", {})
        duck_enabled = bool(duck_cfg.get("enabled", True))
        duck_gain = 10.0 ** (float(duck_cfg.get("attenuation_db", -6.0)) / 20.0)
        attack_ms = float(duck_cfg.get("attack_ms", 120.0))
        release_ms = float(duck_cfg.get("release_ms", 400.0))

        num_segs = len(manifest.segments)
        for idx, seg in enumerate(manifest.segments):
            source_tts_str = seg.rvc_refined_tts_path or seg.raw_tts_path
            if not source_tts_str or not Path(source_tts_str).exists():
                continue

            y, sr = sf.read(source_tts_str, dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if len(y) == 0:
                continue

            raw_dur_sec = len(y) / float(sr)

            if idx + 1 < num_segs:
                slot_end_sec = min(total_timeline_sec, max(seg.start_sec + 0.1, manifest.segments[idx + 1].start_sec - 0.02))
            else:
                slot_end_sec = total_timeline_sec
            max_slot_dur_sec = max(0.15, slot_end_sec - seg.start_sec)

            if seg.duration_ratio > 1.0:
                stretch_rate = min(self.hard_cap_speed, seg.duration_ratio)
            elif seg.duration_ratio < self.min_acceptable_ratio:
                stretch_rate = max(0.90, seg.duration_ratio)
            else:
                stretch_rate = 1.0

            if raw_dur_sec / max(stretch_rate, 0.5) > max_slot_dur_sec:
                collision_free_rate = raw_dur_sec / max_slot_dur_sec
                stretch_rate = min(1.45, max(stretch_rate, collision_free_rate))

            if abs(stretch_rate - 1.0) > 0.03:
                if pyrb is not None:
                    try:
                        y_stretched = pyrb.time_stretch(y, sr, rate=stretch_rate)
                    except Exception:
                        import librosa
                        y_stretched = librosa.effects.time_stretch(y, rate=stretch_rate)
                else:
                    import librosa
                    y_stretched = librosa.effects.time_stretch(y, rate=stretch_rate)
            else:
                y_stretched = y

            if sr != bgm_sr:
                import librosa
                y_stretched = librosa.resample(y_stretched, orig_sr=sr, target_sr=bgm_sr)

            max_slot_samples = int(max_slot_dur_sec * bgm_sr)
            if len(y_stretched) > max_slot_samples > 0:
                y_stretched = y_stretched[:max_slot_samples]

            fade_len = min(int((self.crossfade_ms / 1000.0) * bgm_sr), len(y_stretched) // 4)
            if fade_len > 0:
                y_stretched[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                y_stretched[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

            synced_path = s5_dir / f"seg_{seg.segment_id:04d}_synced.wav"
            sf.write(str(synced_path), y_stretched, bgm_sr)
            seg.time_stretch_rate = round(float(stretch_rate), 3)
            seg.synced_tts_path = str(synced_path)

            start_sample = int(seg.start_sec * bgm_sr)
            end_sample = min(total_samples, start_sample + len(y_stretched))
            actual_len = end_sample - start_sample
            if actual_len <= 0:
                continue

            seg.final_start_sec = round(start_sample / float(bgm_sr), 3)
            seg.final_end_sec = round(end_sample / float(bgm_sr), 3)

            dub_vocal_canvas[start_sample:end_sample, 0] += y_stretched[:actual_len]
            dub_vocal_canvas[start_sample:end_sample, 1] += y_stretched[:actual_len]

            if duck_enabled:
                ducking_envelope[start_sample:end_sample] = duck_gain

        if pyln is not None and np.max(np.abs(dub_vocal_canvas)) > 1e-4:
            meter = pyln.Meter(bgm_sr)
            current_lufs = meter.integrated_loudness(dub_vocal_canvas)
            if not np.isinf(current_lufs) and not np.isnan(current_lufs):
                dub_vocal_canvas = pyln.normalize.loudness(
                    dub_vocal_canvas, current_lufs, self.target_lufs
                )
                logger.info(
                    f"[Stage 5] 더빙 보컬 라우드니스 정규화 완료: {current_lufs:.1f} -> {self.target_lufs} LUFS"
                )
        dub_vocal_canvas = self._apply_peak_limiter(dub_vocal_canvas, self.true_peak_dbtp)

        if duck_enabled:
            ducking_envelope = self._smooth_asymmetric_envelope(
                ducking_envelope, bgm_sr, attack_ms=attack_ms, release_ms=release_ms
            )

        ducked_bgm = bgm_audio * ducking_envelope[:, np.newaxis]
        final_mix = self._apply_peak_limiter(
            dub_vocal_canvas + ducked_bgm, self.true_peak_dbtp
        )

        dub_vocal_path = s5_dir / "dubbed_vocals_master.wav"
        final_mix_path = s5_dir / "final_mixed_master.wav"
        sf.write(str(dub_vocal_path), dub_vocal_canvas, bgm_sr)
        sf.write(str(final_mix_path), final_mix, bgm_sr)

        manifest.dubbed_vocals_master_path = str(dub_vocal_path)
        manifest.final_mixed_audio_path = str(final_mix_path)
        manifest.current_stage = "STAGE5_COMPLETED"
        return manifest
