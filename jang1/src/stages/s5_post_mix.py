"""
Stage 5: CPU 전용 오디오 후처리, 타임 스트레칭, 라우드니스 정규화(-16 LUFS) 및 BGM 자동 더킹(Sidechain Ducking) 믹서.
전 과정 CPU에서 수행되어 VRAM을 0MB 사용합니다.
"""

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
    sf = None  # type: ignore
    pyrb = None  # type: ignore
    pyln = None  # type: ignore


class AudioPostProcessorAndMixer:
    """
    1) pyrubberband로 각 세그먼트의 발화 길이를 허용 시간에 맞게 피치 왜곡 없이 정밀 보정
    2) 전체 타임라인 캔버스에 세그먼트 배치 및 15ms 크로스페이드 적용
    3) pyloudnorm으로 더빙 보컬을 -16 LUFS로 정규화
    4) 대사 구간에서 원본 배경음(no_vocals.wav)을 -6dB 감쇄(Sidechain Ducking)하여 최종 마스터 오디오 생성
    """

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage5_post_mix", {})
        self.sync_cfg = config.get("stage4_tts_and_sync", {}).get("sync_loop", {})
        self.sr_master = int(
            config.get("stage0_media", {}).get("sample_rate_high", 44100)
        )
        self.target_lufs = float(self.cfg.get("target_lufs", -16.0))
        self.hard_cap_speed = float(self.sync_cfg.get("hard_cap_max_speed", 1.25))
        self.work_dir = work_dir

    def run(self, manifest: DubbingManifest) -> DubbingManifest:
        VRAMGuard.clear_vram(tag="Stage5_CPU_Mastering_Start")
        s5_dir = self.work_dir / "temp" / "s5_post_mix"
        s5_dir.mkdir(parents=True, exist_ok=True)

        if sf is None:
            raise ImportError("soundfile 패키지가 필요합니다.")

        # 원본 배경음 트랙 로드 (전체 타임라인 길이 기준점)
        bgm_audio, bgm_sr = sf.read(str(manifest.bgm_audio_path), dtype="float32")
        if bgm_audio.ndim == 1:
            bgm_audio = np.column_stack([bgm_audio, bgm_audio])
        total_samples = len(bgm_audio)

        # 빈 스테레오 더빙 보컬 캔버스 및 더킹 엔벨로프(Gain Envelope) 생성
        dub_vocal_canvas = np.zeros((total_samples, 2), dtype=np.float32)
        ducking_envelope = np.ones(total_samples, dtype=np.float32)

        duck_cfg = self.cfg.get("bgm_ducking", {})
        duck_enabled = bool(duck_cfg.get("enabled", True))
        duck_gain = 10.0 ** (float(duck_cfg.get("attenuation_db", -6.0)) / 20.0)

        # 1. 각 세그먼트별 타임 스트레칭 및 타임라인 어셈블리
        for seg in manifest.segments:
            if not seg.raw_tts_path or not Path(seg.raw_tts_path).exists():
                continue

            y, sr = sf.read(seg.raw_tts_path, dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)

            # 배속 비율(rate) 결정:
            # - R > 1.0: 허용 시간 안에 들어오도록 빠르게 배속 (최대 1.25x 상한)
            # - R < 0.85: 너무 느려지지 않도록 최대 0.90x까지만 살짝 감속하고 나머지는 자연스러운 여백 유지
            if seg.duration_ratio > 1.0:
                stretch_rate = min(self.hard_cap_speed, seg.duration_ratio)
            elif seg.duration_ratio < 0.85:
                stretch_rate = 0.90
            else:
                stretch_rate = 1.0

            if pyrb is not None and abs(stretch_rate - 1.0) > 0.03:
                y_stretched = pyrb.time_stretch(y, sr, rate=stretch_rate)
            else:
                y_stretched = y

            # 마스터 샘플레이트(44.1kHz)로 리샘플링
            if sr != bgm_sr:
                import librosa
                y_stretched = librosa.resample(y_stretched, orig_sr=sr, target_sr=bgm_sr)

            # 15ms 페이드 인/아웃 적용 (클릭 아티팩트 방지)
            fade_len = min(int(0.015 * bgm_sr), len(y_stretched) // 4)
            if fade_len > 0:
                y_stretched[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                y_stretched[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

            synced_path = s5_dir / f"seg_{seg.segment_id:04d}_synced.wav"
            sf.write(str(synced_path), y_stretched, bgm_sr)
            seg.time_stretch_rate = round(float(stretch_rate), 3)
            seg.synced_tts_path = str(synced_path)

            # 타임라인 배치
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

        # 2. 더빙 보컬 라우드니스 정규화 (-16 LUFS)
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

        # 3. Sidechain Ducking 스무딩 (Attack/Release 엔벨로프 스무딩) 및 BGM 합성
        smooth_window = int(0.20 * bgm_sr)
        if smooth_window > 1 and duck_enabled:
            kernel = np.ones(smooth_window, dtype=np.float32) / float(smooth_window)
            ducking_envelope = np.convolve(ducking_envelope, kernel, mode="same")

        ducked_bgm = bgm_audio * ducking_envelope[:, np.newaxis]
        final_mix = np.clip(dub_vocal_canvas + ducked_bgm, -0.98, 0.98)

        dub_vocal_path = s5_dir / "dubbed_vocals_master.wav"
        final_mix_path = s5_dir / "final_mixed_master.wav"
        sf.write(str(dub_vocal_path), dub_vocal_canvas, bgm_sr)
        sf.write(str(final_mix_path), final_mix, bgm_sr)

        manifest.dubbed_vocals_master_path = str(dub_vocal_path)
        manifest.final_mixed_audio_path = str(final_mix_path)
        manifest.current_stage = "STAGE5_COMPLETED"
        return manifest
