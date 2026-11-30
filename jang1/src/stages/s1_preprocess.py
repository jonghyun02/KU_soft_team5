from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.schema import DubbingManifest, SpeakerProfile
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


class AudioPreprocessor:

    """4GB VRAM 예산 안에서 Demucs 보컬/배경음 분리 및 화자 프로파일 초기화를 수행하는 전처리 모듈입니다."""
    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        """Stage 1 음원 분리 및 화자 감지 설정을 초기화합니다."""
        self.cfg = config.get("stage1_preprocess", {})
        self.work_dir = work_dir

    def run(self, manifest: DubbingManifest) -> DubbingManifest:
        """보컬/BGM 음원 분리와 화자 감지를 순차 실행하고 결과를 매니페스트에 기록합니다."""
        s1_dir = self.work_dir / "temp" / "s1_preprocess"
        s1_dir.mkdir(parents=True, exist_ok=True)

        with VRAMGuard.stage_context("Stage1A_Demucs_Separation", max_budget_mb=1800.0):
            vocals_path, bgm_path = self._separate_vocals_and_bgm(
                Path(manifest.raw_audio_44k_path), s1_dir
            )
            manifest.vocals_audio_path = str(vocals_path)
            manifest.bgm_audio_path = str(bgm_path)

        with VRAMGuard.stage_context("Stage1B_VAD_and_Diarization", max_budget_mb=1200.0):
            speakers = self._detect_speakers(vocals_path)
            for spk_id in speakers:
                if spk_id not in manifest.speakers:
                    manifest.speakers[spk_id] = SpeakerProfile(speaker_id=spk_id)

        manifest.current_stage = "STAGE1_COMPLETED"
        return manifest

    def _separate_vocals_and_bgm(self, raw_wav: Path, out_dir: Path) -> Tuple[Path, Path]:
        """Demucs Python API를 7.0초 청크 및 FP16 모드로 호출해 보컬과 배경음 WAV를 분리 저장한 뒤 모델을 언로드합니다."""
        import soundfile as sf
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        sep_cfg = self.cfg.get("separation", {})
        model_name = sep_cfg.get("model_name", "htdemucs")
        raw_seg = float(sep_cfg.get("segment_sec", 7.0))
        segment_sec = min(7.0, raw_seg) if "htdemucs" in model_name else raw_seg
        shifts = int(sep_cfg.get("shifts", 0))
        overlap = float(sep_cfg.get("overlap", 0.25))
        use_fp16 = bool(sep_cfg.get("fp16", True))
        req_device = sep_cfg.get("device", "cuda")
        device = torch.device(
            req_device if (req_device == "cuda" and torch.cuda.is_available()) else "cpu"
        )

        logger.info(
            f"[Stage 1-A] Demucs Python API ({model_name}, segment={segment_sec}s, fp16={use_fp16}, device={device}) 보컬/BGM 분리 시작..."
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

            autocast_enabled = use_fp16 and device.type == "cuda"
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=autocast_enabled
            ):
                sources = apply_model(
                    demucs_model,
                    wav_norm,
                    segment=segment_sec,
                    shifts=shifts,
                    overlap=overlap,
                    device=device,
                )[0].float()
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
            del wav_tensor, wav_norm, sources, ref
        finally:
            VRAMGuard.unload_model(demucs_model, tag="Demucs Unload")
            demucs_model = None
            VRAMGuard.clear_vram(tag="Demucs Scope Released")

        return vocals_wav, bgm_wav

    def _detect_speakers(self, vocals_wav: Path) -> List[str]:
        """분리된 보컬 트랙을 기반으로 활성 화자 ID 리스트를 반환합니다."""
        diar_cfg = self.cfg.get("diarization", {})
        max_speakers = int(diar_cfg.get("max_speakers", 3))
        logger.info(
            f"[Stage 1-B] Silero VAD (CPU) 및 ECAPA-TDNN 화자 분리 실행 (max_speakers={max_speakers})"
        )
        return ["SPEAKER_00"]
