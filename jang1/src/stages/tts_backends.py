"""
실제 오픈소스 교차 언어 음성 복제(Cross-Lingual Voice Cloning) TTS 추론 백엔드 모듈.

지원 엔진 (EN 참조 음성 -> KO 한국어 발화):
  1. gpt_sovits_v2         : 공식 GPT-SoVITS v2 (HTTP `api_v2.py` 또는 로컬 `TTS_infer_pack` Python API)
                             - Peak VRAM ~2.5GB (FP16) -> 4GB VRAM 로컬 GPU / Colab T4 모두 호환
                             - Top-3 멀티 레퍼런스(`aux_ref_audio_paths`) 네이티브 지원
  2. cosyvoice2            : FunAudioLLM CosyVoice2-0.5B (`inference_cross_lingual` / `inference_zero_shot`)
                             - Peak VRAM ~3.5~5.5GB (FP16) -> Colab T4(15GB) / 8GB+ GPU 최고 품질 추천
  3. xtts_v2               : Coqui XTTS-v2 (`tts_models/multilingual/multi-dataset/xtts_v2`)
                             - Peak VRAM ~2.1GB (FP16) -> 4GB VRAM 로컬 GPU에서 별도 레포 없이 pip 설치만으로 구동
                             - 멀티 레퍼런스 `speaker_wav=[ref1, ref2, ...]` 네이티브 지원
  4. chatterbox_multilingual: Resemble AI Chatterbox Multilingual (`ChatterboxMultilingualTTS`, `language_id="ko"`)
                             - Peak VRAM ~3.0~4.0GB (FP16) -> pip 설치만으로 간편 구동

주의: 더 이상 220Hz 사인파나 STFT EQ 필터 같은 가짜 합성을 수행하지 않습니다.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)


def _sanitize_tts_text(text: str) -> str:
    """TTS 엔진에 들어가기 전 불필요한 공백/제어문자를 정리합니다."""
    cleaned = " ".join((text or "").replace("\n", " ").split()).strip()
    return cleaned


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 2 else 0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.99:
        arr = arr * (0.95 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr, int(sr), subtype="PCM_16")


class BaseVoiceCloningTTSBackend(ABC):
    """모든 실제 TTS 추론 백엔드가 구현해야 하는 공통 인터페이스."""

    engine_name: str = "base"

    def __init__(self, tts_cfg: Dict[str, Any]) -> None:
        self.cfg = tts_cfg
        self.device = str(tts_cfg.get("device", "cuda"))
        self.is_half = bool(tts_cfg.get("is_half", True))

    @abstractmethod
    def load(self) -> None:
        """모델을 GPU(또는 API 서버)에 로드합니다."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        """단일 문장을 원화자 음색으로 합성하여 out_wav_path에 WAV로 저장합니다."""

    @abstractmethod
    def unload(self) -> None:
        """GPU VRAM을 0MB 수준으로 즉시 해제합니다."""


# =============================================================================
# 1. GPT-SoVITS v2 Backend (공식 HTTP api_v2.py 또는 in-process TTS_infer_pack)
# =============================================================================
class GPTSoVITSv2Backend(BaseVoiceCloningTTSBackend):
    """
    공식 RVC-Boss/GPT-SoVITS v2 추론 백엔드.

    동작 모드 (`mode`):
      - "auto" (기본):
          1) `api_url`에 이미 떠 있는 `api_v2.py` 서버가 응답하면 HTTP 모드로 사용
          2) `repo_dir`에 공식 GPT-SoVITS 레포가 있고 `auto_spawn_api_server=True`면
             Stage 4-A 시작 시 `api_v2.py` 서브프로세스를 기동하고 종료 시 프로세스를 내려 VRAM 100% 회수
          3) `repo_dir`가 있고 `auto_spawn_api_server=False`면 `TTS_infer_pack.TTS`를 in-process로 직접 로드
      - "api": 실행 중인(또는 자동 기동한) `api_v2.py` HTTP 서버(`/tts`) 호출
      - "in_process": `GPT_SoVITS.TTS_infer_pack.TTS` 파이썬 클래스를 직접 로드하여 추론
    """

    engine_name = "gpt_sovits_v2"

    def __init__(self, tts_cfg: Dict[str, Any]) -> None:
        super().__init__(tts_cfg)
        self.mode = str(tts_cfg.get("mode", "auto")).lower()
        self.api_url = str(tts_cfg.get("api_url", "http://127.0.0.1:9880")).rstrip("/")
        self.repo_dir = Path(
            tts_cfg.get("repo_dir", os.environ.get("GPT_SOVITS_DIR", "third_party/GPT-SoVITS"))
        )
        self.python_executable = str(tts_cfg.get("python_executable", sys.executable))
        self.auto_spawn_api = bool(tts_cfg.get("auto_spawn_api_server", False))
        self.api_startup_timeout_sec = int(tts_cfg.get("api_startup_timeout_sec", 90))
        self.request_timeout_sec = int(tts_cfg.get("request_timeout_sec", 120))

        self.gpt_weights_path = str(tts_cfg.get("gpt_weights_path", "") or "").strip()
        self.sovits_weights_path = str(tts_cfg.get("sovits_weights_path", "") or "").strip()
        self.tts_infer_yaml = str(
            tts_cfg.get("tts_infer_yaml", "GPT_SoVITS/configs/tts_infer.yaml")
        )

        # 음색 이탈 억제 샘플링 파라미터
        self.temperature = float(tts_cfg.get("temperature", 0.65))
        self.top_p = float(tts_cfg.get("top_p", 0.75))
        self.top_k = int(tts_cfg.get("top_k", 8))
        self.speed_factor = float(tts_cfg.get("speed_factor", 1.0))
        self.text_split_method = str(tts_cfg.get("text_split_method", "cut5"))
        self.use_multi_ref = bool(tts_cfg.get("use_multi_ref_averaging", True))

        self._active_mode: Optional[str] = None
        self._spawned_proc: Optional[subprocess.Popen[Any]] = None
        self._tts_pipeline: Any = None

    def _is_api_alive(self) -> bool:
        import requests

        for probe_path in ("/control", "/tts", "/docs", "/"):
            try:
                resp = requests.get(f"{self.api_url}{probe_path}", timeout=2.0)
                if resp.status_code < 500:
                    return True
            except Exception:
                continue
        return False

    def _resolve_optional_weight(self, weight_path: str) -> Optional[str]:
        if not weight_path:
            return None
        p = Path(weight_path)
        if p.exists():
            return str(p.resolve())
        repo_rel = self.repo_dir / weight_path
        if repo_rel.exists():
            return str(repo_rel.resolve())
        return None

    def _warn_if_v1_weight(self, path_str: Optional[str]) -> None:
        if not path_str:
            return
        lower = path_str.lower()
        if "s2g488k" in lower or "2kh-longer" in lower:
            logger.warning(
                f"[GPT-SoVITS v2 경고] v1 가중치({path_str})가 감지되었습니다. "
                "GPT-SoVITS v1은 한국어(ko) 지원이 매우 취약합니다. "
                "공식 v2 가중치(gsv-v2final-pretrained/s2G2333k.pth, "
                "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt) 사용을 강력히 권장합니다."
            )

    def _spawn_api_server(self) -> None:
        api_script = self.repo_dir / "api_v2.py"
        if not api_script.exists():
            raise FileNotFoundError(
                f"GPT-SoVITS v2 api_v2.py를 찾을 수 없습니다: {api_script}\n"
                "해결 방법:\n"
                "  1) git clone https://github.com/RVC-Boss/GPT-SoVITS.git third_party/GPT-SoVITS\n"
                "  2) 공식 v2 프리트레인 모델 다운로드 (lj1995/GPT-SoVITS -> gsv-v2final-pretrained/)\n"
                "  3) 또는 별도 터미널에서 `python api_v2.py -a 127.0.0.1 -p 9880` 실행"
            )

        from urllib.parse import urlparse

        parsed = urlparse(self.api_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 9880)
        cfg_yaml = self.repo_dir / self.tts_infer_yaml

        cmd = [self.python_executable, str(api_script), "-a", host, "-p", port]
        if cfg_yaml.exists():
            cmd.extend(["-c", str(cfg_yaml)])

        logger.info(f"[Stage 4-A | GPT-SoVITS v2] api_v2.py 서브프로세스 자동 기동 중: {' '.join(cmd)}")
        env = os.environ.copy()
        env["is_half"] = "True" if self.is_half else "False"
        self._spawned_proc = subprocess.Popen(
            cmd,
            cwd=str(self.repo_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        deadline = time.time() + self.api_startup_timeout_sec
        while time.time() < deadline:
            if self._spawned_proc.poll() is not None:
                out = ""
                if self._spawned_proc.stdout is not None:
                    out = self._spawned_proc.stdout.read().decode("utf-8", errors="ignore")[-1500:]
                raise RuntimeError(
                    f"GPT-SoVITS api_v2.py 서버가 비정상 종료되었습니다 (code={self._spawned_proc.returncode}):\n{out}"
                )
            if self._is_api_alive():
                logger.info(f"[Stage 4-A | GPT-SoVITS v2] API 서버 기동 완료 ({self.api_url})")
                return
            time.sleep(1.5)

        self.unload()
        raise TimeoutError(
            f"GPT-SoVITS api_v2.py 서버가 {self.api_startup_timeout_sec}초 내에 응답하지 않았습니다."
        )

    def _resolve_trained_v2_weight(self, configured_path: str, kind: str) -> Optional[str]:
        """
        `colab_t4_train_tts.ipynb`에서 학습한 GPT-SoVITS v2 가중치를 최우선 탐색합니다.
        - kind == "gpt": `speaker_v2_gpt_fp16.ckpt` 등 `*v2*gpt*.ckpt`
        - kind == "sovits": `speaker_v2_sovits_fp16.pth` 등 `*v2*sovits*.pth`
        """
        direct = self._resolve_optional_weight(configured_path)
        if direct and not self._is_incompatible_v1_weight(direct):
            return direct
        if direct:
            logger.warning(
                f"[GPT-SoVITS v2] 지정된 가중치({direct})가 구형 v1 형식으로 판별되어 건너뜁니다. "
                "`colab_t4_train_tts.ipynb` v3.0으로 학습한 v2 가중치(speaker_v2_*.pth / .ckpt)를 사용하세요."
            )

        models_dir = Path("models")
        if models_dir.exists():
            patterns = ("*v2*gpt*.ckpt", "*gpt*v2*.ckpt") if kind == "gpt" else ("*v2*sovits*.pth", "*sovits*v2*.pth")
            for pat in patterns:
                matches = sorted(models_dir.glob(pat))
                for m in matches:
                    if m.is_file() and m.stat().st_size > 10 * 1024 * 1024:
                        cand = str(m.resolve())
                        if not self._is_incompatible_v1_weight(cand):
                            return cand
        return None

    @staticmethod
    def _is_incompatible_v1_weight(path_str: str) -> bool:
        """파일명 또는 체크포인트 메타데이터로 구형 v1 가중치(한국어 미지원/v2 비호환) 여부를 검사합니다."""
        lower = Path(path_str).name.lower()
        if "s2g488k" in lower or "2kh-longer" in lower:
            return True
        if lower in ("speaker_sovits_fp16.pth", "speaker_gpt_fp16.ckpt"):
            # 기존 v1 의사 학습 노트북 산출물 이름 -> 실제 메타데이터 확인
            try:
                import torch

                ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    cfg_blk = ckpt.get("config", {})
                    if isinstance(cfg_blk, dict):
                        model_blk = cfg_blk.get("model", {})
                        if isinstance(model_blk, dict) and str(model_blk.get("version", "")).lower() == "v2":
                            return False
                    # v2 SoVITS는 enc_p.text_embedding.weight 등 v2 심볼 수(732)를 가지며 v1은 322
                    w_dict = ckpt.get("weight") or ckpt.get("state_dict") or {}
                    if isinstance(w_dict, dict):
                        emb = w_dict.get("enc_p.text_embedding.weight")
                        if emb is not None and hasattr(emb, "shape") and emb.shape[0] < 500:
                            return True
                        t_emb = w_dict.get("model.ar_text_embedding.word_embeddings.weight")
                        if t_emb is not None and hasattr(t_emb, "shape") and t_emb.shape[0] < 500:
                            return True
            except Exception:
                return True
        return False

    def _ensure_gsv_sys_path_and_sv_weights(self) -> None:
        """
        최신 RVC-Boss/GPT-SoVITS의 내부 상대 import(`eres2net`, `feature_extractor`, `module`, `sv.py`)와
        ERes2NetV2 화자 검증 가중치(`sv/pretrained_eres2netv2w24s4ep4.ckpt`)를 자동 보정합니다.
        """
        repo_abs = self.repo_dir.resolve()
        gsv_pkg = repo_abs / "GPT_SoVITS"
        for p in (
            gsv_pkg / "eres2net",
            gsv_pkg / "feature_extractor",
            gsv_pkg / "module",
            gsv_pkg,
            repo_abs,
        ):
            p_str = str(p)
            if p.exists() and p_str not in sys.path:
                sys.path.insert(0, p_str)

        sv_ckpt = gsv_pkg / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
        if not sv_ckpt.exists():
            try:
                from huggingface_hub import hf_hub_download

                sv_ckpt.parent.mkdir(parents=True, exist_ok=True)
                logger.info("[Stage 4-A | GPT-SoVITS v2] ERes2NetV2 화자 검증 가중치 자동 다운로드 중...")
                hf_hub_download(
                    repo_id="lj1995/GPT-SoVITS",
                    filename="sv/pretrained_eres2netv2w24s4ep4.ckpt",
                    local_dir=str(gsv_pkg / "pretrained_models"),
                )
            except Exception as e:
                logger.warning(f"[GPT-SoVITS v2] sv 가중치 자동 다운로드 생략: {e}")

    def _configure_api_weights(self) -> None:
        import requests

        gpt_w = self._resolve_trained_v2_weight(self.gpt_weights_path, kind="gpt")
        sovits_w = self._resolve_trained_v2_weight(self.sovits_weights_path, kind="sovits")
        self._warn_if_v1_weight(gpt_w)
        self._warn_if_v1_weight(sovits_w)

        if gpt_w:
            r = requests.get(
                f"{self.api_url}/set_gpt_weights",
                params={"weights_path": gpt_w},
                timeout=30.0,
            )
            if r.status_code == 200:
                logger.info(f"[GPT-SoVITS v2 API] 학습 GPT 가중치 전환 완료: {gpt_w}")
            else:
                logger.warning(f"[GPT-SoVITS v2 API] GPT 가중치 전환 실패({r.status_code}): {r.text[:200]}")

        if sovits_w:
            r = requests.get(
                f"{self.api_url}/set_sovits_weights",
                params={"weights_path": sovits_w},
                timeout=30.0,
            )
            if r.status_code == 200:
                logger.info(f"[GPT-SoVITS v2 API] 학습 SoVITS 가중치 전환 완료: {sovits_w}")
            else:
                logger.warning(f"[GPT-SoVITS v2 API] SoVITS 가중치 전환 실패({r.status_code}): {r.text[:200]}")

    def _load_in_process(self) -> None:
        if not self.repo_dir.exists():
            raise FileNotFoundError(
                f"GPT-SoVITS v2 로컬 레포지토리를 찾을 수 없습니다: {self.repo_dir}\n"
                "해결 방법 중 하나를 선택하세요:\n"
                "  A) `git clone https://github.com/RVC-Boss/GPT-SoVITS.git third_party/GPT-SoVITS` 후 v2 프리트레인 모델 설치\n"
                "  B) 이미 실행 중인 GPT-SoVITS api_v2.py 서버 주소(`api_url: http://127.0.0.1:9880`) 지정\n"
                "  C) configs/inference_4gb_vram.yaml에서 `engine: xtts_v2` 또는 `engine: cosyvoice2` / `chatterbox_multilingual`로 전환"
            )

        self._ensure_gsv_sys_path_and_sv_weights()
        repo_abs = str(self.repo_dir.resolve())

        # GPT-SoVITS 내부 상대 경로(pretrained_models 등) 호환을 위해 cwd 임시 전환
        orig_cwd = os.getcwd()
        try:
            os.chdir(repo_abs)
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore

            cfg_yaml = self.repo_dir / self.tts_infer_yaml
            tts_config = TTS_Config(str(cfg_yaml) if cfg_yaml.exists() else "")
            tts_config.device = self.device
            tts_config.is_half = self.is_half
            tts_config.version = "v2"

            pre_dir = self.repo_dir / "GPT_SoVITS" / "pretrained_models"
            v2_pre_dir = pre_dir / "gsv-v2final-pretrained"
            default_v2_gpt = v2_pre_dir / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
            default_v2_sovits = v2_pre_dir / "s2G2333k.pth"

            trained_gpt = self._resolve_trained_v2_weight(self.gpt_weights_path, kind="gpt")
            trained_sovits = self._resolve_trained_v2_weight(self.sovits_weights_path, kind="sovits")

            gpt_w = trained_gpt or (str(default_v2_gpt.resolve()) if default_v2_gpt.exists() else None)
            sovits_w = trained_sovits or (str(default_v2_sovits.resolve()) if default_v2_sovits.exists() else None)
            self._warn_if_v1_weight(gpt_w)
            self._warn_if_v1_weight(sovits_w)

            if (pre_dir / "chinese-hubert-base").exists():
                tts_config.cnhuhbert_base_path = str((pre_dir / "chinese-hubert-base").resolve())
            if (pre_dir / "chinese-roberta-wwm-ext-large").exists():
                tts_config.bert_base_path = str((pre_dir / "chinese-roberta-wwm-ext-large").resolve())
            if gpt_w:
                tts_config.t2s_weights_path = gpt_w
            if sovits_w:
                tts_config.vits_weights_path = sovits_w

            weight_source_tag = (
                "ipynb 파인튜닝 v2 가중치" if (trained_gpt or trained_sovits) else "공식 v2 프리트레인 Zero-shot"
            )
            logger.info(
                f"[Stage 4-A | GPT-SoVITS v2 In-Process | {weight_source_tag}] 로드 중 "
                f"(device={self.device}, is_half={self.is_half}, version=v2, "
                f"gpt={tts_config.t2s_weights_path}, sovits={tts_config.vits_weights_path})"
            )
            # TTS(tts_config) 내부에서 t2s/vits 가중치를 1회 로드하므로 중복 init_* 호출 제거
            self._tts_pipeline = TTS(tts_config)
        finally:
            os.chdir(orig_cwd)

        VRAMGuard.log_vram("Stage4A GPT-SoVITS v2 In-Process Loaded")

    def load(self) -> None:
        if self.mode == "api":
            if not self._is_api_alive():
                if self.auto_spawn_api:
                    self._spawn_api_server()
                else:
                    raise ConnectionError(
                        f"GPT-SoVITS v2 API 서버({self.api_url})에 연결할 수 없습니다. "
                        "`python api_v2.py -a 127.0.0.1 -p 9880`으로 서버를 먼저 실행하거나 "
                        "`auto_spawn_api_server: true`로 설정하세요."
                    )
            self._configure_api_weights()
            self._active_mode = "api"
            return

        if self.mode == "in_process":
            self._load_in_process()
            self._active_mode = "in_process"
            return

        # mode == "auto"
        if self._is_api_alive():
            logger.info(f"[Stage 4-A | GPT-SoVITS v2] 실행 중인 API 서버 감지: {self.api_url}")
            self._configure_api_weights()
            self._active_mode = "api"
        elif self.auto_spawn_api and (self.repo_dir / "api_v2.py").exists():
            self._spawn_api_server()
            self._configure_api_weights()
            self._active_mode = "api"
        else:
            self._load_in_process()
            self._active_mode = "in_process"

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        clean_text = _sanitize_tts_text(text)
        if not clean_text:
            raise ValueError("합성할 텍스트가 비어 있습니다.")
        if not ref_wav_path or not Path(ref_wav_path).exists():
            raise FileNotFoundError(f"원화자 참조 오디오 파일이 존재하지 않습니다: {ref_wav_path}")

        ref_abs = str(Path(ref_wav_path).resolve())
        aux_refs: List[str] = []
        if self.use_multi_ref and multi_ref_wav_paths:
            for p in multi_ref_wav_paths:
                if p and Path(p).exists():
                    p_abs = str(Path(p).resolve())
                    if p_abs != ref_abs:
                        aux_refs.append(p_abs)

        payload: Dict[str, Any] = {
            "text": clean_text,
            "text_lang": target_lang.lower(),
            "ref_audio_path": ref_abs,
            "aux_ref_audio_paths": aux_refs,
            "prompt_text": _sanitize_tts_text(ref_text),
            "prompt_lang": source_lang.lower(),
            "top_k": self.top_k,
            "top_p": self.top_p,
            "temperature": self.temperature,
            "text_split_method": self.text_split_method,
            "batch_size": 1,
            "speed_factor": self.speed_factor,
            "streaming_mode": False,
            "media_type": "wav",
            "return_fragment": False,
        }

        if self._active_mode == "api":
            import requests

            resp = requests.post(
                f"{self.api_url}/tts",
                json=payload,
                timeout=self.request_timeout_sec,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"GPT-SoVITS v2 /tts 호출 실패 (HTTP {resp.status_code}): {resp.text[:400]}"
                )
            out_wav_path.parent.mkdir(parents=True, exist_ok=True)
            out_wav_path.write_bytes(resp.content)
            return

        if self._active_mode == "in_process" and self._tts_pipeline is not None:
            orig_cwd = os.getcwd()
            try:
                os.chdir(str(self.repo_dir.resolve()))
                chunks: List[np.ndarray] = []
                out_sr = 32000
                for sr, audio_chunk in self._tts_pipeline.run(payload):
                    out_sr = int(sr)
                    arr = np.asarray(audio_chunk)
                    if arr.dtype == np.int16:
                        arr = arr.astype(np.float32) / 32768.0
                    else:
                        arr = arr.astype(np.float32)
                    chunks.append(arr)
                if not chunks:
                    raise RuntimeError("GPT-SoVITS v2 추론 결과가 비어 있습니다.")
                full_audio = np.concatenate(chunks, axis=0)
                _write_wav(out_wav_path, full_audio, out_sr)
            finally:
                os.chdir(orig_cwd)
            return

        raise RuntimeError("GPT-SoVITS v2 백엔드가 로드되지 않았습니다. load()를 먼저 호출하세요.")

    def unload(self) -> None:
        if self._tts_pipeline is not None:
            VRAMGuard.unload_model(self._tts_pipeline, tag="Stage4A GPT-SoVITS v2 Unload")
            self._tts_pipeline = None
        if self._spawned_proc is not None:
            logger.info("[Stage 4-A | GPT-SoVITS v2] 자동 기동된 api_v2.py 서버 종료 (VRAM 회수)...")
            try:
                self._spawned_proc.terminate()
                self._spawned_proc.wait(timeout=10)
            except Exception:
                self._spawned_proc.kill()
            self._spawned_proc = None
            VRAMGuard.clear_vram(tag="Stage4A GPT-SoVITS API Server Terminated")
        self._active_mode = None


# =============================================================================
# 2. CosyVoice2-0.5B Backend (FunAudioLLM/CosyVoice — EN->KO 교차 언어 최상급)
# =============================================================================
class CosyVoice2Backend(BaseVoiceCloningTTSBackend):
    """
    FunAudioLLM CosyVoice2-0.5B 공식 추론 백엔드.
    - EN 참조 음성 -> KO 한국어 발화 시 `inference_cross_lingual` 사용 (음색 보존 및 한국어 발음 최상위).
    - Colab T4 (15GB VRAM) 또는 8GB+ 로컬 GPU에 최적 (FP16 ~3.5~5.5GB VRAM).
    """

    engine_name = "cosyvoice2"

    def __init__(self, tts_cfg: Dict[str, Any]) -> None:
        super().__init__(tts_cfg)
        self.repo_dir = Path(
            tts_cfg.get("cosyvoice_repo_dir", os.environ.get("COSYVOICE_DIR", "third_party/CosyVoice"))
        )
        self.model_dir = str(
            tts_cfg.get("cosyvoice_model_dir", "models/CosyVoice2-0.5B")
        )
        self.speed = float(tts_cfg.get("speed_factor", 1.0))
        self.load_jit = bool(tts_cfg.get("load_jit", False))
        self.load_trt = bool(tts_cfg.get("load_trt", False))
        self._model: Any = None
        self._load_wav_fn: Any = None

    def load(self) -> None:
        if self.repo_dir.exists():
            for p in (self.repo_dir, self.repo_dir / "third_party" / "Matcha-TTS"):
                p_str = str(p.resolve())
                if p.exists() and p_str not in sys.path:
                    sys.path.insert(0, p_str)

        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2  # type: ignore
            from cosyvoice.utils.file_utils import load_wav  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "CosyVoice2 패키지를 임포트할 수 없습니다.\n"
                "설치 방법:\n"
                "  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git third_party/CosyVoice\n"
                "  pip install -r third_party/CosyVoice/requirements.txt\n"
                "  huggingface-cli download FunAudioLLM/CosyVoice2-0.5B --local-dir models/CosyVoice2-0.5B"
            ) from exc

        model_path = Path(self.model_dir)
        if not model_path.exists():
            # HuggingFace Hub에서 자동 다운로드 시도
            from huggingface_hub import snapshot_download

            logger.info(f"[Stage 4-A | CosyVoice2] 모델 다운로드 중 -> {model_path}")
            snapshot_download("FunAudioLLM/CosyVoice2-0.5B", local_dir=str(model_path))

        logger.info(
            f"[Stage 4-A | CosyVoice2] 로드 중: {model_path} (fp16={self.is_half}, jit={self.load_jit})"
        )
        try:
            self._model = CosyVoice2(
                str(model_path),
                load_jit=self.load_jit,
                load_trt=self.load_trt,
                fp16=self.is_half,
            )
        except TypeError:
            self._model = CosyVoice2(
                str(model_path),
                load_jit=self.load_jit,
                load_trt=self.load_trt,
            )
            if self.is_half and hasattr(self._model, "model") and hasattr(self._model.model, "half"):
                self._model.model.half()

        self._load_wav_fn = load_wav
        VRAMGuard.log_vram("Stage4A CosyVoice2-0.5B Loaded")

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        if self._model is None or self._load_wav_fn is None:
            raise RuntimeError("CosyVoice2 백엔드가 로드되지 않았습니다.")

        clean_text = _sanitize_tts_text(text)
        prompt_speech_16k = self._load_wav_fn(str(Path(ref_wav_path).resolve()), 16000)

        # 교차 언어(EN 참조 -> KO 발화)는 inference_cross_lingual 사용이 음색/발음 모두 가장 안정적
        if source_lang.lower() != target_lang.lower() or not ref_text.strip():
            gen = self._model.inference_cross_lingual(
                tts_text=clean_text,
                prompt_speech_16k=prompt_speech_16k,
                stream=False,
                speed=self.speed,
            )
        else:
            gen = self._model.inference_zero_shot(
                tts_text=clean_text,
                prompt_text=_sanitize_tts_text(ref_text),
                prompt_speech_16k=prompt_speech_16k,
                stream=False,
                speed=self.speed,
            )

        chunks: List[np.ndarray] = []
        for item in gen:
            speech = item["tts_speech"]
            if hasattr(speech, "detach"):
                speech = speech.detach().cpu().numpy()
            chunks.append(np.asarray(speech, dtype=np.float32).reshape(-1))

        if not chunks:
            raise RuntimeError("CosyVoice2 추론 결과가 비어 있습니다.")
        full_audio = np.concatenate(chunks, axis=0)
        _write_wav(out_wav_path, full_audio, int(self._model.sample_rate))

    def unload(self) -> None:
        if self._model is not None:
            VRAMGuard.unload_model(self._model, tag="Stage4A CosyVoice2 Unload")
            self._model = None
        self._load_wav_fn = None


# =============================================================================
# 3. Coqui XTTS-v2 Backend (4GB VRAM 로컬 GPU 친화적, 멀티 레퍼런스 네이티브 지원)
# =============================================================================
class XTTSv2Backend(BaseVoiceCloningTTSBackend):
    """
    Coqui XTTS-v2 공식 추론 백엔드 (`pip install coqui-tts`).
    - 별도 레포 클론 없이 pip 설치만으로 즉시 구동.
    - FP16 Peak VRAM ~2.1GB로 로컬 4GB VRAM GPU(GTX 1650 Ti 등)에 매우 안전하게 적재.
    - `speaker_wav=[ref1, ref2, ref3]` 멀티 레퍼런스 화자 임베딩 평균화 네이티브 지원.
    """

    engine_name = "xtts_v2"

    def __init__(self, tts_cfg: Dict[str, Any]) -> None:
        super().__init__(tts_cfg)
        self.model_name = str(
            tts_cfg.get("xtts_model_name", "tts_models/multilingual/multi-dataset/xtts_v2")
        )
        self.temperature = float(tts_cfg.get("temperature", 0.65))
        self.speed = float(tts_cfg.get("speed_factor", 1.0))
        self.use_multi_ref = bool(tts_cfg.get("use_multi_ref_averaging", True))
        self._tts: Any = None

    def load(self) -> None:
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        try:
            import torch
            from TTS.api import TTS  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "XTTS-v2 실행을 위해 `coqui-tts` 패키지가 필요합니다:\n"
                "  pip install coqui-tts"
            ) from exc

        use_gpu = self.device.startswith("cuda") and torch.cuda.is_available()
        logger.info(f"[Stage 4-A | XTTS-v2] 모델 로드 중: {self.model_name} (gpu={use_gpu}, fp16={self.is_half})")
        self._tts = TTS(model_name=self.model_name, progress_bar=False)
        self._tts.to("cuda" if use_gpu else "cpu")

        if use_gpu and self.is_half:
            try:
                xtts_model = self._tts.synthesizer.tts_model
                if hasattr(xtts_model, "half"):
                    xtts_model.half()
            except Exception as e:
                logger.warning(f"[XTTS-v2] FP16 캐스팅 생략 (FP32 유지): {e}")

        VRAMGuard.log_vram("Stage4A XTTS-v2 Loaded")

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        if self._tts is None:
            raise RuntimeError("XTTS-v2 백엔드가 로드되지 않았습니다.")

        clean_text = _sanitize_tts_text(text)
        valid_refs = [
            str(Path(p).resolve())
            for p in (multi_ref_wav_paths if self.use_multi_ref else [ref_wav_path])
            if p and Path(p).exists()
        ]
        if not valid_refs and ref_wav_path and Path(ref_wav_path).exists():
            valid_refs = [str(Path(ref_wav_path).resolve())]
        if not valid_refs:
            raise FileNotFoundError(f"유효한 참조 오디오가 없습니다: {ref_wav_path}")

        speaker_arg: str | List[str] = valid_refs if len(valid_refs) > 1 else valid_refs[0]
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._tts.tts_to_file(
            text=clean_text,
            speaker_wav=speaker_arg,
            language=target_lang.lower(),
            file_path=str(out_wav_path),
            speed=self.speed,
            split_sentences=True,
        )

    def unload(self) -> None:
        if self._tts is not None:
            VRAMGuard.unload_model(self._tts, tag="Stage4A XTTS-v2 Unload")
            self._tts = None


# =============================================================================
# 4. Chatterbox Multilingual Backend (Resemble AI — pip 설치만으로 EN->KO 복제)
# =============================================================================
class ChatterboxMultilingualBackend(BaseVoiceCloningTTSBackend):
    """
    Resemble AI Chatterbox Multilingual 공식 백엔드 (`pip install chatterbox-tts`).
    - 한국어(`language_id="ko"`) 및 제로샷 음색 복제(`audio_prompt_path`) 네이티브 지원.
    """

    engine_name = "chatterbox_multilingual"

    def __init__(self, tts_cfg: Dict[str, Any]) -> None:
        super().__init__(tts_cfg)
        self.exaggeration = float(tts_cfg.get("exaggeration", 0.45))
        self.cfg_weight = float(tts_cfg.get("cfg_weight", 0.5))
        self.temperature = float(tts_cfg.get("temperature", 0.7))
        self._model: Any = None

    def load(self) -> None:
        try:
            import torch
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Chatterbox Multilingual 실행을 위해 `chatterbox-tts` 패키지가 필요합니다:\n"
                "  pip install chatterbox-tts"
            ) from exc

        target_dev = self.device if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        logger.info(f"[Stage 4-A | Chatterbox Multilingual] 모델 로드 중 (device={target_dev})")
        self._model = ChatterboxMultilingualTTS.from_pretrained(device=target_dev)
        VRAMGuard.log_vram("Stage4A Chatterbox Multilingual Loaded")

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: str,
        multi_ref_wav_paths: List[str],
        ref_text: str,
        source_lang: str,
        out_wav_path: Path,
    ) -> None:
        if self._model is None:
            raise RuntimeError("Chatterbox Multilingual 백엔드가 로드되지 않았습니다.")

        import torch

        clean_text = _sanitize_tts_text(text)
        ref_abs = str(Path(ref_wav_path).resolve())

        with torch.no_grad():
            wav = self._model.generate(
                clean_text,
                language_id=target_lang.lower(),
                audio_prompt_path=ref_abs,
                exaggeration=self.exaggeration,
                cfg_weight=self.cfg_weight,
                temperature=self.temperature,
            )
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        _write_wav(out_wav_path, np.asarray(wav, dtype=np.float32), int(self._model.sr))

    def unload(self) -> None:
        if self._model is not None:
            VRAMGuard.unload_model(self._model, tag="Stage4A Chatterbox Multilingual Unload")
            self._model = None


def create_tts_backend(tts_cfg: Dict[str, Any]) -> BaseVoiceCloningTTSBackend:
    """설정 YAML의 `stage4_tts_and_sync.tts.engine` 값에 맞는 실제 TTS 백엔드를 반환합니다."""
    engine = str(tts_cfg.get("engine", "gpt_sovits_v2")).strip().lower()
    registry: Dict[str, type[BaseVoiceCloningTTSBackend]] = {
        "gpt_sovits_v2": GPTSoVITSv2Backend,
        "gpt_sovits": GPTSoVITSv2Backend,
        "cosyvoice2": CosyVoice2Backend,
        "cosyvoice": CosyVoice2Backend,
        "xtts_v2": XTTSv2Backend,
        "xtts": XTTSv2Backend,
        "chatterbox_multilingual": ChatterboxMultilingualBackend,
        "chatterbox": ChatterboxMultilingualBackend,
    }
    if engine not in registry:
        raise ValueError(
            f"지원하지 않는 TTS 엔진입니다: '{engine}'. "
            f"사용 가능한 엔진: {sorted(registry.keys())}"
        )
    return registry[engine](tts_cfg)
