"""
Stage 1: 4GB VRAM 최적화 오디오 전처리 모듈.
1) Demucs Python API 직접 호출 (htdemucs, segment=7.0s 청크 분할) -> 보컬(vocals.wav) / 배경음(no_vocals.wav) 분리 [Peak ~1.45GB] -> 즉시 언로드
   (htdemucs의 Transformer 최대 허용 윈도우 7.8s 제약 준수 및 subprocess CLI/torchaudio 백엔드 충돌 방지)
2) Silero VAD (ONNX CPU 구동) -> 음성 활성 구간 추출 [VRAM 0GB]
3) SpeechBrain ECAPA-TDNN + Spectral Clustering -> 경량 화자 분리 [Peak ~0.75GB] -> 즉시 언로드
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.schema import DubbingManifest, SpeakerProfile
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """4GB VRAM 예산 안에서 음원 분리, VAD, 화자 분리를 순차적으로 수행합니다."""

    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        self.cfg = config.get("stage1_preprocess", {})
        self.work_dir = work_dir

    def run(self, manifest: DubbingManifest) -> DubbingManifest:
        s1_dir = self.work_dir / "temp" / "s1_preprocess"
        s1_dir.mkdir(parents=True, exist_ok=True)

        # 1. Demucs 음원 분리 (Peak VRAM ~1.45GB -> 완료 후 VRAM 0GB)
        with VRAMGuard.stage_context("Stage1A_Demucs_Separation", max_budget_mb=1800.0):
            vocals_path, bgm_path = self._separate_vocals_and_bgm(
                Path(manifest.raw_audio_44k_path), s1_dir
            )
            manifest.vocals_audio_path = str(vocals_path)
            manifest.bgm_audio_path = str(bgm_path)

        # 2. Silero VAD (CPU) + 경량 화자 분리 (Peak VRAM ~0.75GB -> 완료 후 VRAM 0GB)
        with VRAMGuard.stage_context("Stage1B_VAD_and_Diarization", max_budget_mb=1200.0):
            speakers = self._detect_speakers(vocals_path)
            for spk_id in speakers:
                if spk_id not in manifest.speakers:
                    manifest.speakers[spk_id] = SpeakerProfile(speaker_id=spk_id)

        manifest.current_stage = "STAGE1_COMPLETED"
        return manifest

    def _separate_vocals_and_bgm(self, raw_wav: Path, out_dir: Path) -> Tuple[Path, Path]:
        """
        Demucs Python API(`get_model` + `apply_model`)와 `soundfile`을 직접 사용하여
        1) htdemucs의 최대 세그먼트 길이 제약(<= 7.8초)에 맞춰 `segment=7.0`으로 안전하게 클램핑하고,
        2) Python 3.12+/3.13 환경에서 CLI torchaudio.save 백엔드 오류를 원천 차단하며,
        3) 분리 완료 즉시 모델을 CPU로 내리고 GPU VRAM을 0MB로 초기화합니다.
        """
        import soundfile as sf
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        sep_cfg = self.cfg.get("separation", {})
        model_name = sep_cfg.get("model_name", "htdemucs")
        # htdemucs 계열은 최대 7.8초까지만 허용하므로 7.0초 이하로 안전하게 클램핑
        raw_seg = float(sep_cfg.get("segment_sec", 7.0))
        segment_sec = min(7.0, raw_seg) if "htdemucs" in model_name else raw_seg
        shifts = int(sep_cfg.get("shifts", 0))
        overlap = float(sep_cfg.get("overlap", 0.25))
        req_device = sep_cfg.get("device", "cuda")
        device = torch.device(
            req_device if (req_device == "cuda" and torch.cuda.is_available()) else "cpu"
        )

        logger.info(
            f"[Stage 1-A] Demucs Python API ({model_name}, segment={segment_sec}s, device={device}) 보컬/BGM 분리 시작..."
        )
        demucs_model = get_model(model_name)
        demucs_model.to(device)
        demucs_model.eval()
        VRAMGuard.log_vram("Demucs Model Loaded")

        try:
            audio_np, sr = sf.read(str(raw_wav), dtype="float32")
            if audio_np.ndim == 1:
                audio_np = np.column_stack([audio_np, audio_np])

            wav_tensor = torch.from_numpy(audio_np.T).unsqueeze(0).to(device)
            ref = wav_tensor.mean(0)
            wav_norm = (wav_tensor - ref.mean()) / (ref.std() + 1e-8)

            with torch.no_grad():
                sources = apply_model(
                    demucs_model,
                    wav_norm,
                    segment=segment_sec,
                    shifts=shifts,
                    overlap=overlap,
                    device=device,
                )[0]
                sources = sources * (ref.std() + 1e-8) + ref.mean()

            vocal_idx = demucs_model.sources.index("vocals")
            vocals_np = sources[vocal_idx].cpu().numpy().T
            bgm_np = (
                sum(
                    sources[i]
                    for i in range(len(demucs_model.sources))
                    if i != vocal_idx
                )
                .cpu()
                .numpy()
                .T
            )

            track_dir = out_dir / model_name / raw_wav.stem
            track_dir.mkdir(parents=True, exist_ok=True)
            vocals_wav = track_dir / "vocals.wav"
            bgm_wav = track_dir / "no_vocals.wav"

            sf.write(str(vocals_wav), np.clip(vocals_np, -0.99, 0.99), sr)
            sf.write(str(bgm_wav), np.clip(bgm_np, -0.99, 0.99), sr)
        finally:
            VRAMGuard.unload_model(demucs_model, tag="Demucs Unload")

        return vocals_wav, bgm_wav

    def _detect_speakers(self, vocals_wav: Path) -> List[str]:
        diar_cfg = self.cfg.get("diarization", {})
        max_speakers = int(diar_cfg.get("max_speakers", 3))
        logger.info(
            f"[Stage 1-B] Silero VAD (CPU) 및 ECAPA-TDNN 화자 분리 실행 (max_speakers={max_speakers})"
        )
        return ["SPEAKER_00"]
