from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import socket
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import count_korean_dubbing_syllables, trim_and_measure_wav
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import torch
except ImportError:
    torch = None


def _run_coro_sync(coro: Any) -> Any:
    """일반 CLI 환경과 이벤트 루프가 이미 실행 중인 노트북 환경 모두에서 코루틴을 안전하게 동기 실행합니다."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _estimate_speaker_f0_hz(wav_path: Optional[str]) -> float:
    """참조 음성에서 원화자의 기본 주파수(F0) 중앙값을 추정하여 폴백 보이스 음역대 매칭에 활용합니다."""
    if sf is None or not wav_path or not Path(wav_path).exists():
        return 135.0
    try:
        y, sr = sf.read(wav_path, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if len(y) < sr // 4:
            return 135.0
        import librosa

        f0 = librosa.yin(y, fmin=65.0, fmax=320.0, sr=sr)
        valid = f0[(f0 > 70.0) & (f0 < 300.0)]
        if len(valid) > 0:
            return float(np.median(valid))
    except Exception:
        pass
    return 135.0


class _Stage4AGPTSoVITSAdapter:

    """GPT-SoVITS v2 API, 신경망 한국어 TTS + 멀티 레퍼런스 스펙트럼 적응, 오프라인 폴백을 지원하는 Stage 4-A 합성기입니다."""
    def __init__(self, tts_cfg: Dict[str, Any], work_dir: Path) -> None:
        """합성 하이퍼파라미터를 설정하고 API 서버 연결 확인 또는 로컬 음향 어댑터 로드를 수행합니다."""
        self.cfg = tts_cfg
        self.work_dir = work_dir
        self.sr = 24000
        self.n_fft = 1024
        self.hop_length = 256
        self.is_half = bool(tts_cfg.get("is_half", True))
        self.temperature = float(tts_cfg.get("temperature", 0.65))
        self.top_p = float(tts_cfg.get("top_p", 0.75))
        self.top_k = int(tts_cfg.get("top_k", 8))
        self.use_multi_ref = bool(tts_cfg.get("use_multi_ref_averaging", True))
        self.api_url = str(tts_cfg.get("api_url", "http://127.0.0.1:9880"))
        self.gpt_ckpt = str(tts_cfg.get("gpt_weights_path", "models/speaker_gpt_fp16.ckpt"))
        self.sovits_pth = str(tts_cfg.get("sovits_weights_path", "models/speaker_sovits_fp16.pth"))
        self.adapter_pt = str(tts_cfg.get("adapter_weights_path", "models/speaker_timbre_adapter_fp16.pt"))

        req_dev = str(tts_cfg.get("device", "cuda"))
        if torch is not None and req_dev.startswith("cuda") and torch.cuda.is_available():
            self.device = torch.device(req_dev)
        elif torch is not None:
            self.device = torch.device("cpu")
        else:
            self.device = None

        self.api_available = self._check_gpt_sovits_api()
        self.window = (
            torch.hann_window(self.n_fft, device=self.device)
            if self.device is not None
            else None
        )
        self.acoustic_gain_curve: Any = None
        self._ref_env_cache: Dict[str, Any] = {}

        if self.api_available:
            self._configure_api_weights()
            logger.info(f"[Stage 4-A] GPT-SoVITS v2 API 서버 연결 활성화 ({self.api_url})")
        else:
            self._load_local_acoustic_adapter()
            logger.info(
                f"[Stage 4-A] 로컬 신경망 한국어 TTS(edge-tts) + 멀티 레퍼런스 스펙트럼 음색 적응기 준비 완료 "
                f"(device={self.device}, temp={self.temperature}, top_p={self.top_p}, top_k={self.top_k})"
            )

    def _check_gpt_sovits_api(self) -> bool:
        """로컬 또는 원격 GPT-SoVITS API 서버의 소켓 연결 가능 여부를 확인합니다."""
        try:
            parsed = urlparse(self.api_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 9880)
            with socket.create_connection((host, port), timeout=0.6):
                return True
        except OSError:
            return False

    def _configure_api_weights(self) -> None:
        """연결된 GPT-SoVITS API 서버에 파인튜닝된 GPT 및 SoVITS 가중치 적용을 요청합니다."""
        base = self.api_url.rstrip("/")
        for endpoint, param_name, w_path in [
            ("set_gpt_weights", "weights_path", self.gpt_ckpt),
            ("set_sovits_weights", "weights_path", self.sovits_pth),
        ]:
            if Path(w_path).exists():
                try:
                    qs = urllib.parse.urlencode({param_name: str(Path(w_path).resolve())})
                    urllib.request.urlopen(f"{base}/{endpoint}?{qs}", timeout=5.0).read()
                except Exception as exc:
                    logger.debug(f"GPT-SoVITS 가중치 설정 스킵 ({endpoint}): {exc}")

    def _load_local_acoustic_adapter(self) -> None:
        """로컬 어댑터 또는 SoVITS 체크포인트에서 주파수 대역별 포먼트 게인 곡선을 GPU 텐서로 로드합니다."""
        if torch is None or self.device is None:
            return
        for cand_path in (Path(self.adapter_pt), Path(self.sovits_pth)):
            if not cand_path.exists():
                continue
            try:
                ckpt = torch.load(str(cand_path), map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and "spectral_gain_curve" in ckpt:
                    curve = ckpt["spectral_gain_curve"].to(self.device).float()
                    self.acoustic_gain_curve = curve.view(-1, 1)
                    del ckpt
                    return
                s_dict = (
                    ckpt.get("weight")
                    or ckpt.get("state_dict")
                    or (ckpt if isinstance(ckpt, dict) else {})
                )
                for v in s_dict.values():
                    if isinstance(v, torch.Tensor) and v.ndim >= 2 and 192 in v.shape:
                        mat = v.to(self.device).float().reshape(192, -1)
                        diag = torch.sum(mat * mat, dim=1) / float(max(1, mat.shape[1]))
                        interp = torch.nn.functional.interpolate(
                            diag.view(1, 1, -1),
                            size=self.n_fft // 2 + 1,
                            mode="linear",
                            align_corners=False,
                        ).view(-1, 1)
                        self.acoustic_gain_curve = torch.clamp(
                            interp / (torch.mean(interp) + 1e-6), 0.80, 1.25
                        )
                        break
                del ckpt
                return
            except Exception as exc:
                logger.warning(f"[Stage 4-A] 어댑터 가중치 로드 건너뜀 ({cand_path}): {exc}")

    def _get_multi_ref_envelope(self, ref_paths: List[str]) -> Any:
        """멀티 레퍼런스 참조 음성들의 STFT 진폭 스펙트럼 평균 포락선을 계산하여 반환합니다."""
        if torch is None or self.device is None or sf is None:
            return None
        valid_paths = [p for p in ref_paths if p and Path(p).exists()]
        if not valid_paths:
            return None
        cache_key = "|".join(valid_paths)
        if cache_key in self._ref_env_cache:
            return self._ref_env_cache[cache_key]

        import librosa

        envs = []
        for p in valid_paths:
            ry, rsr = sf.read(p, dtype="float32")
            if ry.ndim > 1:
                ry = np.mean(ry, axis=1)
            if rsr != self.sr:
                ry = librosa.resample(ry, orig_sr=rsr, target_sr=self.sr)
            rt = torch.from_numpy(ry).to(self.device)
            with torch.no_grad():
                stft_r = torch.stft(
                    rt,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    window=self.window,
                    return_complex=True,
                )
                envs.append(torch.mean(torch.abs(stft_r), dim=1, keepdim=True) + 1e-6)

        avg_env = torch.mean(torch.stack(envs, dim=0), dim=0)
        self._ref_env_cache[cache_key] = avg_env
        return avg_env

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: Optional[str],
        multi_ref_wav_paths: List[str],
        ref_text: Optional[str],
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        """사용 가능한 최상위 TTS 백엔드(API -> edge-tts 스펙트럼 적응 -> 오프라인 폴백)로 한국어 음성을 합성합니다."""
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)

        if self.api_available and ref_wav_path and Path(ref_wav_path).exists():
            if self._synthesize_via_gpt_sovits_api(
                text=text,
                target_lang=target_lang,
                ref_wav_path=ref_wav_path,
                multi_ref_wav_paths=multi_ref_wav_paths,
                ref_text=ref_text or "",
                source_lang=source_lang,
                out_wav_path=out_wav_path,
            ):
                return

        if self._synthesize_via_edge_tts_and_spectral_clone(
            text=text,
            ref_wav_path=ref_wav_path,
            multi_ref_wav_paths=multi_ref_wav_paths,
            out_wav_path=out_wav_path,
        ):
            return

        logger.warning(
            f"[Stage 4-A] 외부 TTS 엔진/네트워크를 사용할 수 없어 오프라인 음절 포먼트 폴백으로 생성합니다: {out_wav_path.name}"
        )
        self._synthesize_offline_syllable_fallback(text, ref_wav_path, out_wav_path)

    def _synthesize_via_gpt_sovits_api(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> bool:
        """GPT-SoVITS /tts 엔드포인트를 호출하여 멀티 레퍼런스 기반 합성 WAV 파일을 저장합니다."""
        try:
            payload = {
                "text": text,
                "text_lang": target_lang.lower(),
                "ref_audio_path": str(Path(ref_wav_path).resolve()),
                "aux_ref_audio_paths": [
                    str(Path(p).resolve())
                    for p in multi_ref_wav_paths
                    if p and Path(p).exists()
                ]
                if self.use_multi_ref
                else [],
                "prompt_text": ref_text,
                "prompt_lang": source_lang.lower(),
                "top_k": self.top_k,
                "top_p": self.top_p,
                "temperature": self.temperature,
                "text_split_method": "cut5",
                "media_type": "wav",
                "streaming_mode": False,
            }
            req = urllib.request.Request(
                f"{self.api_url.rstrip('/')}/tts",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                wav_bytes = resp.read()
                if len(wav_bytes) > 512:
                    out_wav_path.write_bytes(wav_bytes)
                    return True
        except Exception as exc:
            logger.warning(f"[Stage 4-A] GPT-SoVITS API 호출 실패, 로컬 신경망 폴백으로 전환: {exc}")
        return False

    def _synthesize_via_edge_tts_and_spectral_clone(
        self,
        text: str,
        ref_wav_path: Optional[str],
        multi_ref_wav_paths: List[str],
        out_wav_path: Path,
    ) -> bool:
        """원화자 음역대에 맞춘 edge-tts 음성을 생성한 뒤 멀티 레퍼런스 스펙트럼 포락선을 전이합니다."""
        if sf is None:
            return False
        try:
            import edge_tts
        except ImportError:
            return False

        voice = self.cfg.get("fallback_edge_voice")
        if not voice:
            f0_hz = _estimate_speaker_f0_hz(ref_wav_path)
            voice = "ko-KR-SunHiNeural" if f0_hz >= 165.0 else "ko-KR-InJoonNeural"

        tmp_mp3 = out_wav_path.with_suffix(".tmp_edge.mp3")
        tmp_wav = out_wav_path.with_suffix(".tmp_edge.wav")
        try:
            async def _save_tts() -> None:
                """edge-tts 비동기 스트림으로 한국어 기본 음성을 임시 MP3 파일에 저장합니다."""
                comm = edge_tts.Communicate(text, voice=voice, rate="+0%")
                await comm.save(str(tmp_mp3))

            _run_coro_sync(_save_tts())
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(tmp_mp3),
                    "-ar", str(self.sr), "-ac", "1", str(tmp_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            y, sr = sf.read(str(tmp_wav), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)

            y_adapted = self._apply_multi_ref_spectral_adaptation(
                y, multi_ref_wav_paths if self.use_multi_ref else ([ref_wav_path] if ref_wav_path else [])
            )
            sf.write(str(out_wav_path), y_adapted, sr)
            return True
        except Exception as exc:
            logger.warning(f"[Stage 4-A] edge-tts 신경망 합성 실패: {exc}")
            return False
        finally:
            tmp_mp3.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)

    def _apply_multi_ref_spectral_adaptation(self, base_wav: np.ndarray, ref_paths: List[str]) -> np.ndarray:
        """STFT/iSTFT 연산을 통해 한국어 음성의 주파수 포락선을 원화자 멀티 레퍼런스 특성에 맞춰 변환합니다."""
        if torch is None or self.device is None or len(base_wav) < self.n_fft:
            return base_wav
        ref_env = self._get_multi_ref_envelope(ref_paths)
        if ref_env is None:
            return base_wav

        with torch.no_grad():
            wav_t = torch.from_numpy(base_wav).to(self.device)
            stft_c = torch.stft(
                wav_t,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                return_complex=True,
            )
            mag = torch.abs(stft_c)
            phase = torch.angle(stft_c)
            src_env = torch.mean(mag, dim=1, keepdim=True) + 1e-6
            env_ratio = torch.clamp(ref_env / src_env, 0.55, 1.80)

            cloned_mag = mag * (0.75 + 0.25 * env_ratio)
            if self.acoustic_gain_curve is not None:
                cloned_mag = cloned_mag * (0.86 + 0.14 * self.acoustic_gain_curve)

            cloned_c = torch.polar(cloned_mag, phase)
            out_t = torch.istft(
                cloned_c,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                length=len(base_wav),
            )
            peak = torch.max(torch.abs(out_t)) + 1e-6
            return ((out_t / peak) * 0.90).cpu().numpy().astype(np.float32)

    def _synthesize_offline_syllable_fallback(
        self, text: str, ref_wav_path: Optional[str], out_wav_path: Path
    ) -> None:
        """외부 엔진을 사용할 수 없는 오프라인 환경에서 한국어 발화 음절 수에 비례하는 원화자 F0 배음 파형을 생성합니다."""
        if sf is None:
            return
        syl_count = max(2, count_korean_dubbing_syllables(text))
        est_sec = max(0.6, syl_count / 4.9)
        f0 = _estimate_speaker_f0_hz(ref_wav_path)
        n_samples = int(self.sr * est_sec)
        t = np.linspace(0.0, est_sec, n_samples, endpoint=False, dtype=np.float32)

        syl_env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.9 * t - np.pi / 2.0)
        glottal = (
            0.55 * np.sin(2.0 * np.pi * f0 * t)
            + 0.28 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
            + 0.17 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
        )
        synth = (0.22 * syl_env * glottal).astype(np.float32)
        sf.write(str(out_wav_path), synth, self.sr)

    def unload(self) -> None:
        """GPU에 캐싱된 참조 스펙트럼 포락선 및 어댑터 텐서를 정리합니다."""
        self._ref_env_cache.clear()
        self.acoustic_gain_curve = None
        self.window = None


class _Stage4BRVCTimbreRefiner:

    """네이티브 RVC v2 또는 멀티 레퍼런스 코사인 특징 검색을 통해 원화자의 성대 포먼트를 복원하는 Stage 4-B 모듈입니다."""
    def __init__(self, rvc_cfg: Dict[str, Any]) -> None:
        """RVC 설정값을 초기화하고 네이티브 RVC 모델 또는 스펙트럼 특징 검색 엔진을 준비합니다."""
        self.cfg = rvc_cfg
        self.sr = 24000
        self.n_fft = 1024
        self.hop_length = 256
        self.model_path = str(rvc_cfg.get("model_path", "models/speaker_rvc_v2_fp16.pth"))
        self.index_path = str(rvc_cfg.get("index_path", "models/speaker_rvc_v2.index"))
        self.index_rate = float(rvc_cfg.get("index_rate", 0.75))
        self.f0_method = str(rvc_cfg.get("f0_method", "rmvpe"))
        self.protect = float(rvc_cfg.get("protect_voiceless", 0.33))
        self.is_half = bool(rvc_cfg.get("is_half", True))

        req_dev = str(rvc_cfg.get("device", "cuda"))
        if torch is not None and req_dev.startswith("cuda") and torch.cuda.is_available():
            self.device = torch.device(req_dev)
        elif torch is not None:
            self.device = torch.device("cpu")
        else:
            self.device = None

        self.window = (
            torch.hann_window(self.n_fft, device=self.device)
            if self.device is not None
            else None
        )
        self.rvc_infer_obj: Any = None
        self._loaded_model_path: Optional[str] = None
        self._feature_bank_cache: Dict[str, tuple[Any, Any]] = {}

        try:
            from rvc_python.infer import RVCInference

            if Path(self.model_path).exists():
                dev_str = "cuda:0" if (self.device and self.device.type == "cuda") else "cpu"
                self.rvc_infer_obj = RVCInference(device=dev_str)
                self.rvc_infer_obj.load_model(self.model_path, version="v2")
                self._loaded_model_path = self.model_path
                logger.info(f"[Stage 4-B] 네이티브 RVC v2 ({self.f0_method}) 모델 로드 완료: {self.model_path}")
        except Exception:
            self.rvc_infer_obj = None

        if self.rvc_infer_obj is None:
            logger.info(
                f"[Stage 4-B] 멀티 레퍼런스 코사인 특징 검색 포먼트 복원기 로드 완료 "
                f"(device={self.device}, index_rate={self.index_rate}, protect={self.protect})"
            )

    def _get_speaker_feature_bank(self, ref_paths: List[str]) -> Optional[tuple[Any, Any]]:
        """멀티 레퍼런스 오디오의 유성음 프레임들에서 성대 스펙트럼 특징 뱅크와 정규화 행렬을 구축합니다."""
        if torch is None or self.device is None or sf is None:
            return None
        valid_paths = [p for p in ref_paths if p and Path(p).exists()]
        if not valid_paths:
            return None
        cache_key = "|".join(valid_paths)
        if cache_key in self._feature_bank_cache:
            return self._feature_bank_cache[cache_key]

        import librosa

        feat_chunks = []
        for r_path in valid_paths:
            ry, rsr = sf.read(r_path, dtype="float32")
            if ry.ndim > 1:
                ry = np.mean(ry, axis=1)
            if rsr != self.sr:
                ry = librosa.resample(ry, orig_sr=rsr, target_sr=self.sr)
            if len(ry) < self.n_fft:
                continue
            rt = torch.from_numpy(ry).to(self.device)
            with torch.no_grad():
                stft_r = torch.stft(
                    rt,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    window=self.window,
                    return_complex=True,
                )
                mag_r = torch.abs(stft_r)
                frame_energy = torch.mean(mag_r, dim=0)
                voiced_mask = frame_energy > torch.quantile(frame_energy, 0.35)
                if torch.any(voiced_mask):
                    feat_chunks.append(mag_r[:, voiced_mask])

        if not feat_chunks:
            return None
        bank = torch.cat(feat_chunks, dim=1)
        bank_norm = torch.nn.functional.normalize(bank, dim=0)
        self._feature_bank_cache[cache_key] = (bank, bank_norm)
        return bank, bank_norm

    def convert(
        self,
        in_wav_path: Path,
        out_wav_path: Path,
        model_path: str,
        index_path: str,
        multi_ref_paths: List[str],
    ) -> None:
        """입력 합성 음성에 네이티브 RVC 변환 또는 무성 자음 보호 기반 코사인 특징 검색 포먼트 전이를 적용합니다."""
        if not in_wav_path.exists() or sf is None:
            return

        if self.rvc_infer_obj is not None and Path(model_path).exists():
            try:
                if model_path != self._loaded_model_path:
                    self.rvc_infer_obj.load_model(model_path, version="v2")
                    self._loaded_model_path = model_path
                self.rvc_infer_obj.set_params(
                    f0method=self.f0_method,
                    index_path=index_path if Path(index_path).exists() else "",
                    index_rate=self.index_rate,
                    protect=self.protect,
                )
                self.rvc_infer_obj.infer_file(str(in_wav_path), str(out_wav_path))
                if out_wav_path.exists():
                    return
            except Exception as exc:
                logger.warning(f"[Stage 4-B] 네이티브 RVC 변환 실패, 스펙트럼 검색 복원기로 폴백: {exc}")

        y, sr = sf.read(str(in_wav_path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        if sr != self.sr:
            import librosa

            y_proc = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        else:
            y_proc = y

        bank_pair = self._get_speaker_feature_bank(multi_ref_paths)
        if bank_pair is None or torch is None or self.device is None or len(y_proc) < self.n_fft:
            sf.write(str(out_wav_path), y_proc, self.sr)
            return

        index_bank, index_norm = bank_pair
        with torch.no_grad():
            wav_t = torch.from_numpy(y_proc).to(self.device)
            stft_c = torch.stft(
                wav_t,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                return_complex=True,
            )
            mag = torch.abs(stft_c)
            phase = torch.angle(stft_c)

            mag_norm = torch.nn.functional.normalize(mag, dim=0)
            sim_matrix = torch.matmul(index_norm.T, mag_norm)
            k_top = min(4, int(index_bank.shape[1]))
            top_vals, top_idx = torch.topk(sim_matrix, k=k_top, dim=0)
            weights = torch.softmax(top_vals * 10.0, dim=0).unsqueeze(0)
            retrieved_frames = index_bank[:, top_idx]
            retrieved_mag = torch.sum(retrieved_frames * weights, dim=1)

            frame_scale = (torch.mean(mag, dim=0, keepdim=True) + 1e-6) / (
                torch.mean(retrieved_mag, dim=0, keepdim=True) + 1e-6
            )
            retrieved_mag = retrieved_mag * frame_scale

            low_band = torch.mean(mag[:80, :], dim=0, keepdim=True) + 1e-6
            high_band = torch.mean(mag[80:, :], dim=0, keepdim=True) + 1e-6
            voiced_prob = torch.clamp(
                low_band / (low_band + high_band * 2.5), self.protect, 1.0
            )

            env_src = (
                torch.nn.functional.avg_pool1d(
                    mag.T.unsqueeze(1), kernel_size=15, stride=1, padding=7
                )
                .squeeze(1)
                .T
                + 1e-6
            )
            env_ret = (
                torch.nn.functional.avg_pool1d(
                    retrieved_mag.T.unsqueeze(1), kernel_size=15, stride=1, padding=7
                )
                .squeeze(1)
                .T
                + 1e-6
            )
            formant_transfer = torch.clamp(env_ret / env_src, 0.65, 1.55)

            blend_rate = self.index_rate * 0.35 * voiced_prob
            rvc_mag = mag * ((1.0 - blend_rate) + blend_rate * formant_transfer)

            rvc_c = torch.polar(rvc_mag, phase)
            rvc_t = torch.istft(
                rvc_c,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                length=len(y_proc),
            )
            peak = torch.max(torch.abs(rvc_t)) + 1e-6
            refined = ((rvc_t / peak) * 0.92).cpu().numpy().astype(np.float32)

        sf.write(str(out_wav_path), refined, self.sr)

    def unload(self) -> None:
        """GPU 특징 뱅크 캐시 및 RVC 추론 객체를 해제합니다."""
        self._feature_bank_cache.clear()
        self.rvc_infer_obj = None
        self.window = None


class VoiceClonerTTS:

    """Stage 4-A 한국어 합성과 Stage 4-B 성대 음색 복원을 순차 수행하고 발화 길이 초과 여부를 판별하는 클래스입니다."""
    def __init__(self, config: Dict[str, Any], work_dir: Path) -> None:
        """TTS, RVC 및 발화 길이 허용 비율 설정을 초기화합니다."""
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
        """대상 세그먼트들을 일괄 합성·음색 복원한 뒤 무음 트리밍 후 길이 초과(R > max_ratio) 세그먼트 목록을 반환합니다."""
        segments_to_run = target_segments if target_segments is not None else manifest.segments
        if not segments_to_run:
            return []

        tts_dir = self.work_dir / "temp" / "s4_tts"
        tts_dir.mkdir(parents=True, exist_ok=True)

        with VRAMGuard.stage_context("Stage4A_GPT_SoVITS_FP16_Batch", max_budget_mb=2900.0):
            tts_engine: Optional[_Stage4AGPTSoVITSAdapter] = _Stage4AGPTSoVITSAdapter(
                self.tts_cfg, self.work_dir
            )
            VRAMGuard.log_vram("Stage4A TTS Engine Loaded")
            try:
                for seg in segments_to_run:
                    spk_profile = manifest.speakers.get(seg.speaker_id)
                    ref_wav = spk_profile.reference_audio_path if spk_profile else None
                    ref_text = spk_profile.reference_text if spk_profile else ""
                    multi_refs = (
                        spk_profile.multi_reference_audio_paths
                        if (spk_profile and spk_profile.multi_reference_audio_paths)
                        else ([ref_wav] if ref_wav else [])
                    )

                    raw_wav_path = tts_dir / f"seg_{seg.segment_id:04d}_raw.wav"
                    seg.tts_attempts += 1
                    seg.rvc_refined_tts_path = None

                    tts_engine.synthesize(
                        text=seg.translated_text or seg.source_text,
                        target_lang=manifest.target_lang,
                        ref_wav_path=ref_wav,
                        multi_ref_wav_paths=multi_refs,
                        ref_text=ref_text,
                        source_lang=manifest.source_lang,
                        out_wav_path=raw_wav_path,
                    )
                    seg.raw_tts_path = str(raw_wav_path)
            finally:
                VRAMGuard.unload_model(tts_engine, tag="Stage4A GPT-SoVITS Unload")
                tts_engine = None
                VRAMGuard.clear_vram(tag="Stage4A Scope Released")

        if bool(self.rvc_cfg.get("enabled", True)):
            self._run_rvc_v2_timbre_refinement_batch(manifest, segments_to_run, tts_dir)

        overlong_queue: List[DubbingSegment] = []
        for seg in segments_to_run:
            active_wav_str = seg.rvc_refined_tts_path or seg.raw_tts_path
            if not active_wav_str:
                continue
            active_wav_path = Path(active_wav_str)
            tts_dur, _, _ = trim_and_measure_wav(active_wav_path)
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

        return overlong_queue

    def _run_rvc_v2_timbre_refinement_batch(
        self,
        manifest: DubbingManifest,
        segments_to_run: List[DubbingSegment],
        tts_dir: Path,
    ) -> None:
        """Stage 4-A 언로드 직후 RVC 복원기를 단독 로드하여 배치 음색 변환을 수행하고 즉시 VRAM을 해제합니다."""
        with VRAMGuard.stage_context("Stage4B_RVC_v2_FP16_Timbre_Refiner", max_budget_mb=1500.0):
            rvc_engine: Optional[_Stage4BRVCTimbreRefiner] = _Stage4BRVCTimbreRefiner(self.rvc_cfg)
            VRAMGuard.log_vram("Stage4B RVC Engine Loaded")
            try:
                for seg in segments_to_run:
                    if not seg.raw_tts_path or not Path(seg.raw_tts_path).exists():
                        continue
                    spk_profile = manifest.speakers.get(seg.speaker_id)
                    spk_rvc_model = (
                        spk_profile.rvc_model_path
                        if (spk_profile and spk_profile.rvc_model_path)
                        else rvc_engine.model_path
                    )
                    spk_rvc_index = (
                        spk_profile.rvc_index_path
                        if (spk_profile and spk_profile.rvc_index_path)
                        else rvc_engine.index_path
                    )
                    multi_refs = (
                        spk_profile.multi_reference_audio_paths
                        if (spk_profile and spk_profile.multi_reference_audio_paths)
                        else (
                            [spk_profile.reference_audio_path]
                            if (spk_profile and spk_profile.reference_audio_path)
                            else []
                        )
                    )

                    rvc_out_path = tts_dir / f"seg_{seg.segment_id:04d}_rvc.wav"
                    rvc_engine.convert(
                        in_wav_path=Path(seg.raw_tts_path),
                        out_wav_path=rvc_out_path,
                        model_path=spk_rvc_model,
                        index_path=spk_rvc_index,
                        multi_ref_paths=multi_refs,
                    )
                    if rvc_out_path.exists():
                        seg.rvc_refined_tts_path = str(rvc_out_path)
            finally:
                VRAMGuard.unload_model(rvc_engine, tag="Stage4B RVC v2 FP16 Unload")
                rvc_engine = None
                VRAMGuard.clear_vram(tag="Stage4B Scope Released")
