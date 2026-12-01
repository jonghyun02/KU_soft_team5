"""오디오 파형 로드·리샘플링 유틸리티 및 사전학습 `kyutai/mimi` 신경망 오디오 코덱 모듈."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from libs.config import DEFAULT_MIMI_MODEL, EDarchConfig

SAMPLE_RATE = 24_000
FRAME_RATE = 12.5
SAMPLES_PER_FRAME = int(SAMPLE_RATE / FRAME_RATE)

_RESAMPLER_CACHE: dict[tuple[int, int, str, str], torchaudio.transforms.Resample] = {}


def resample_wav(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """변환기를 캐싱하여 오디오 파형 텐서를 목표 샘플링 레이트로 고속 리샘플링합니다."""
    if orig_sr == target_sr:
        return wav
    key = (orig_sr, target_sr, str(wav.dtype), str(wav.device))
    resampler = _RESAMPLER_CACHE.get(key)
    if resampler is None:
        if len(_RESAMPLER_CACHE) >= 16:
            _RESAMPLER_CACHE.clear()
        resampler = torchaudio.transforms.Resample(
            orig_freq=orig_sr, new_freq=target_sr, dtype=wav.dtype
        ).to(wav.device)
        _RESAMPLER_CACHE[key] = resampler
    return resampler(wav)


def load_mono_wav_24k(
    wav_path: Path | str,
    target_sr: int = SAMPLE_RATE,
    keep_channel_dim: bool = False,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> torch.Tensor:
    """오디오 파일 전체 또는 지정된 시간 구간만 읽어 모노 채널 및 목표 샘플레이트(기본 24kHz)로 변환합니다."""
    path_str = str(wav_path)
    try:
        if start_sec is not None and end_sec is not None:
            with sf.SoundFile(path_str, mode="r") as sfile:
                sr = int(sfile.samplerate)
                total_frames = len(sfile)
                s_frame = max(0, min(int(start_sec * sr), total_frames))
                e_frame = max(s_frame, min(int(end_sec * sr) + 1, total_frames))
                if e_frame <= s_frame:
                    empty = torch.zeros(0, dtype=torch.float32)
                    return empty.unsqueeze(0) if keep_channel_dim else empty
                sfile.seek(s_frame)
                data = sfile.read(e_frame - s_frame, dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(path_str, dtype="float32", always_2d=True)

        if data.size == 0:
            empty = torch.zeros(0, dtype=torch.float32)
            return empty.unsqueeze(0) if keep_channel_dim else empty
        mono = torch.from_numpy(data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]).float()
        if int(sr) != target_sr:
            mono = resample_wav(mono, int(sr), target_sr)
        mono = mono.contiguous()
        return mono.unsqueeze(0) if keep_channel_dim else mono
    except Exception:
        wav, sr = torchaudio.load(path_str)
        mono = wav.mean(dim=0, keepdim=False).float()
        if sr != target_sr:
            mono = resample_wav(mono, sr, target_sr)
        if start_sec is not None and end_sec is not None:
            s_i = max(0, min(int(start_sec * target_sr), mono.numel()))
            e_i = max(s_i, min(int(end_sec * target_sr), mono.numel()))
            mono = mono[s_i:e_i].contiguous()
        return mono.unsqueeze(0) if keep_channel_dim else mono


class ExternalMimiCodec(nn.Module):
    """HuggingFace transformers 또는 moshi 패키지의 사전학습 Mimi 코덱(`kyutai/mimi`) 래퍼입니다."""

    def __init__(self, cfg: EDarchConfig, model_id: str = DEFAULT_MIMI_MODEL):
        """사전학습 Mimi 가중치를 로드하고 모델 설정과의 코드북·샘플레이트 정합성을 검증합니다."""
        super().__init__()
        if cfg.num_codebooks_per_stream < 1:
            raise ValueError(
                f"num_codebooks_per_stream({cfg.num_codebooks_per_stream})은 1 이상이어야 합니다."
            )
        self.hop_length = int(round(cfg.sample_rate / cfg.frame_rate))
        self.num_codebooks = cfg.num_codebooks_per_stream
        self.model_id = model_id
        self._backend: str = ""
        try:
            from transformers import MimiModel

            self.mimi = MimiModel.from_pretrained(model_id)
            self._backend = "transformers"
        except Exception as tf_exc:
            try:
                from huggingface_hub import hf_hub_download
                from moshi.models import loaders

                mimi_weight = hf_hub_download(model_id, loaders.MIMI_NAME)
                mimi = loaders.get_mimi(mimi_weight, device="cpu")
                mimi.set_num_codebooks(self.num_codebooks)
                self.mimi = mimi
                self._backend = "moshi"
            except Exception as moshi_exc:
                raise RuntimeError(
                    f"사전학습 Mimi 코덱({model_id}) 로드에 실패했습니다. "
                    f"transformers 오류: {tf_exc} | moshi 오류: {moshi_exc}"
                ) from tf_exc

        if self._backend == "transformers":
            mimi_cfg = getattr(self.mimi, "config", None)
            codebook_size = int(getattr(mimi_cfg, "codebook_size", 2048))
            max_q = getattr(mimi_cfg, "num_quantizers", None)
            mimi_sr = getattr(mimi_cfg, "sampling_rate", None)
        else:
            codebook_size = int(getattr(self.mimi, "cardinality", 2048))
            max_q = getattr(self.mimi, "total_codebooks", None)
            mimi_sr = getattr(self.mimi, "sample_rate", None)

        if cfg.audio_card < codebook_size:
            raise ValueError(
                f"모델 audio_card({cfg.audio_card})가 Mimi 코덱({model_id})의 "
                f"codebook_size({codebook_size})보다 작습니다."
            )
        if max_q is not None and self.num_codebooks > int(max_q):
            raise ValueError(
                f"요청한 코드북 수({self.num_codebooks})가 Mimi 코덱({model_id})의 "
                f"최대 코드북 수({max_q})를 초과합니다."
            )
        if mimi_sr is not None and int(mimi_sr) != cfg.sample_rate:
            raise ValueError(
                f"모델 sample_rate({cfg.sample_rate})와 Mimi 코덱 sample_rate({mimi_sr})가 불일치합니다."
            )

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """오디오 파형을 사전학습 Mimi 코덱으로 양자화하여 `[B, Q, T]` 정수 코드 텐서를 반환합니다."""
        ref_param = next(self.mimi.parameters(), None)
        if ref_param is not None:
            waveform = waveform.to(device=ref_param.device, dtype=ref_param.dtype)
        rem = waveform.shape[-1] % self.hop_length
        if rem != 0:
            waveform = F.pad(waveform, (0, self.hop_length - rem))
        if self._backend == "transformers":
            out = self.mimi.encode(waveform, num_quantizers=self.num_codebooks)
            return out.audio_codes.long()
        return self.mimi.encode(waveform)[:, : self.num_codebooks, :].long()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Mimi 코드북 토큰 `[B, Q, T]`를 연속 오디오 파형 텐서로 디코딩합니다."""
        ref_param = next(self.mimi.parameters(), None)
        if ref_param is not None:
            codes = codes.to(device=ref_param.device)
        codes = codes[:, : self.num_codebooks, :].long()
        if self._backend == "transformers":
            return self.mimi.decode(codes).audio_values
        return self.mimi.decode(codes)


def resolve_inference_codec(
    cfg: EDarchConfig,
    device: torch.device,
    mimi_model_id: Optional[str] = None,
) -> ExternalMimiCodec:
    """추론용 사전학습 Mimi 코덱(`kyutai/mimi` 또는 지정 경로)을 로드해 eval 모드로 반환합니다."""
    resolved_id = mimi_model_id or DEFAULT_MIMI_MODEL
    codec = ExternalMimiCodec(cfg, model_id=resolved_id).to(device)
    return codec.eval()
