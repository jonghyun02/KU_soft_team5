from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict

from src.schema import DubbingManifest

logger = logging.getLogger(__name__)


class MediaProcessor:

    """FFmpeg를 이용해 원본 영상의 오디오/무음 비디오 분리(Demux)와 최종 더빙 영상 병합(Mux)을 수행합니다."""
    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        """고음질 샘플레이트, 비디오 코덱, 출력 오디오 비트레이트 설정을 초기화합니다."""
        self.cfg = config.get("stage0_media", {})
        self.sr_high = int(self.cfg.get("sample_rate_high", 44100))
        self.video_codec = self.cfg.get("video_codec", "copy")
        self.audio_bitrate = self.cfg.get("audio_output_bitrate", "256k")
        self.work_dir = work_dir

    def demux_input_video(self, manifest: DubbingManifest) -> DubbingManifest:
        """입력 영상에서 44.1kHz 스테레오 WAV 오디오와 무손실 무음 비디오 스트림을 분리 추출합니다."""
        src_video = Path(manifest.source_video)
        if not src_video.exists():
            raise FileNotFoundError(f"입력 영상을 찾을 수 없습니다: {src_video}")

        temp_dir = self.work_dir / "temp" / "s0_media"
        temp_dir.mkdir(parents=True, exist_ok=True)

        raw_wav = temp_dir / "raw_44k.wav"
        silent_video = temp_dir / "video_only.mp4"

        logger.info(f"[Stage 0] FFmpeg 오디오 추출 중 -> {raw_wav}")
        cmd_audio = [
            "ffmpeg", "-y", "-i", str(src_video),
            "-vn", "-acodec", "pcm_s16le",
            "-ar", str(self.sr_high), "-ac", "2",
            str(raw_wav),
        ]
        subprocess.run(cmd_audio, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        logger.info(f"[Stage 0] FFmpeg 무음 비디오 스트림 복사 중 -> {silent_video}")
        cmd_video = [
            "ffmpeg", "-y", "-i", str(src_video),
            "-an", "-vcodec", self.video_codec,
            str(silent_video),
        ]
        subprocess.run(cmd_video, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        manifest.raw_audio_44k_path = str(raw_wav)
        manifest.silent_video_path = str(silent_video)
        manifest.current_stage = "STAGE0_COMPLETED"
        return manifest

    def mux_final_video(self, manifest: DubbingManifest, output_video_path: Path) -> DubbingManifest:
        """무음 비디오 스트림과 마스터링된 더빙 오디오를 결합하여 최종 MP4 파일을 생성합니다."""
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

        cmd_mux = [
            "ffmpeg", "-y",
            "-i", str(manifest.silent_video_path),
            "-i", str(manifest.final_mixed_audio_path),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", self.audio_bitrate,
            "-map", "0:v:0", "-map", "1:a:0",
            "-shortest",
            str(output_video_path),
        ]
        logger.info(f"[Stage 5 -> Final] 최종 더빙 비디오 패키징 중 -> {output_video_path}")
        subprocess.run(cmd_mux, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        manifest.final_output_video_path = str(output_video_path)
        manifest.current_stage = "COMPLETED"
        return manifest
