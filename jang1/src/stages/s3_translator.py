"""
Stage 3: 영어(EN) -> 한국어(KO) 고품질 문맥 더빙 번역기 & PS-TTS v3.0 리랭커 통합 모듈.

[v3.0 번역 품질 핵심 개선]
1. 7B/8B 고성능 한-영 모델 우선 로드 & VRAM 자동 적응 오프로딩:
   - `EXAONE-3.5-7.8B-Instruct` (LG AI Research 한-영 특화) 또는 `Qwen2.5-7B-Instruct` GGUF를 최우선 사용합니다.
   - `auto_download_7b_gguf: true` 설정 시 Hugging Face에서 공식 Q4_K_M GGUF를 자동 다운로드합니다.
   - GPU VRAM 크기를 자동 감지하여 4GB 로컬 GPU에서는 22개 레이어 부분 오프로딩(~2.5GB),
     Colab T4(15GB)/8GB+ GPU에서는 전 레이어(-1) 100% GPU 고속 추론을 적용합니다.
2. 학습-추론 프롬프트 불일치(Train-Inference Mismatch) 해소:
   - 구형 1-Step 파인튜닝 3B 모델(`qwen2.5-3b-en2ko-dubbing`)이 로드된 경우 학습 당시와 동일한
     1-Step 프롬프트(`{"translation": "..."}`)로 자동 매칭해 과적합 깨짐을 방지합니다.
   - 7B/8B Instruct 모델(또는 v3 멀티태스크 학습 모델)은 슬라이딩 윈도우 2-Step 체인으로 구동합니다.
3. 스마트 초안 보존(Early-Accept) & 오염 후보 자동 필터링:
   - Step 1의 자연스러운 문맥 번역 초안(`draft_ko`)이 이미 목표 음절 범위(0.82x ~ 1.15x) 안에 들어오면
     불필요한 패러프레이징으로 번역 품질이 훼손되지 않도록 초안을 우선 보존합니다.
   - 한자/일본어 누출, 미번역 영어 잔존, JSON 파편이 섞인 불량 후보는 자동 제거하고,
     Step 1 초안 자체에 오염이 감지되면 저온(temperature=0.1)으로 1회 자동 재번역합니다.
4. Zero-VRAM PS-TTS v3.0 리랭커 연동:
   - `draft_semantic_ko`를 의미 기준점(Anchor)으로 넘겨 의미가 훼손된 후보가 채택되지 않도록 보장합니다.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pstts.ps_comet_reranker import ZeroVRAMPSReranker
from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import count_korean_dubbing_syllables
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    import llama_cpp
    from llama_cpp import Llama
except ImportError:
    llama_cpp = None  # type: ignore
    Llama = None  # type: ignore

_CJK_JP_LEAK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u31f0-\u31ff]")
_JSON_ARTIFACT_RE = re.compile(r'[\{\}\[\]]|"(draft_ko|translation|candidates)"')

STEP1_CONTEXT_SEMANTIC_SYSTEM_PROMPT = (
    "당신은 영어(EN) 강의 및 인터뷰 영상을 한국어(KO)로 옮기는 전문 방송 더빙 번역가입니다.\n"
    "앞뒤 문맥과 전문용어집을 참고하여, 현재 영어 문장을 한국어 원어민이 듣기에 가장 자연스럽고 "
    "정확한 '한국어 강의 구어체(~합니다, ~입니다, ~살펴보겠습니다, ~할 수 있습니다)'로 번역하세요.\n"
    "[필수 규칙]\n"
    "1. 영어 어순(SVO) 직역투('~에 의해', '그것은 ~이다')를 피하고 자연스러운 한국어 어순으로 의역하세요.\n"
    "2. 앞뒤 문맥을 보고 대명사(it, they, this)가 가리키는 대상을 자연스럽게 연결하세요.\n"
    "3. [영-한 전문용어집]에 있는 용어는 반드시 지정된 한국어 표기를 그대로 사용하세요.\n"
    "4. 한자(중국어), 일본어, 불필요한 영어 원문 문장을 절대 섞지 마세요. (GPU, AI, API 같은 표준 약어만 허용)\n"
    "5. 반드시 순수 JSON 형식 {\"draft_ko\": \"자연스러운 한국어 번역문\"} 으로만 응답하세요."
)

STEP2_KOREAN_PARAPHRASE_SYSTEM_PROMPT = (
    "당신은 한국어 더빙 대본 윤문 및 길이 조율 전문가입니다.\n"
    "[1차 한국어 번역 초안]의 핵심 정보, 전문용어, 숫자, 자연스러운 구어체(~합니다/~해요)를 100% 유지하면서, "
    "성우가 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(±12%)에 맞도록 다듬은 "
    "{num_candidates}개의 한국어 후보 문장을 작성하세요.\n"
    "[필수 규칙]\n"
    "1. 원문과 초안의 핵심 의미를 절대 빠뜨리거나 없는 내용을 지어내지 마세요.\n"
    "2. 초안이 목표보다 길면 중복 수식어·불필요한 조사만 간결하게 압축하고, 짧으면 자연스러운 구어체 연결어로 보완하세요.\n"
    "3. 한자(중국어), 일본어, 영어 문장 섞기 금지.\n"
    "4. 반드시 순수 JSON 형식 {{\"candidates\": [\"후보1\", \"후보2\", \"후보3\"]}} 로만 응답하세요."
)

# 구형 1-Step 파인튜닝 3B 모델(colab_t4_train_llm.ipynb v1/v2)과 100% 동일한 학습 프롬프트
LEGACY_1STEP_SYSTEM_PROMPT = (
    "당신은 영어(EN) 강의 및 인터뷰 영상을 한국어(KO)로 더빙하는 전문 더빙 작가입니다. "
    "눈으로 읽는 자막이 아니라 성우가 입으로 자연스럽게 발화할 '한국어 구어체 더빙 대본'을 작성하세요.\n"
    "[핵심 규칙]\n"
    "1. 어조: 자연스러운 한국어 강의/설명 구어체('~합니다', '~입니다', '~해 볼까요?')를 사용하고 번역투를 피하세요.\n"
    "2. 발화 음절 수 엄수: 실제 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(target_syllables, ±15%) 이내에 들어오도록 문장 길이를 조절하세요.\n"
    "3. 출력 형식: 반드시 JSON 형식 {\"translation\": \"한국어 더빙 대사\"} 로만 응답하세요."
)


class _LLMBackendHandle:
    """llama.cpp CUDA와 PyTorch CUDA(Transformers + LoRA)를 단일 chat 인터페이스로 통합하는 래퍼."""

    def __init__(
        self,
        backend_type: str,
        model_label: str = "",
        is_legacy_1step_model: bool = False,
        llama_model: Any = None,
        pt_model: Any = None,
        pt_tokenizer: Any = None,
        device: Any = None,
    ) -> None:
        self.backend_type = backend_type
        self.model_label = model_label
        self.is_legacy_1step_model = is_legacy_1step_model
        self.llama_model = llama_model
        self.pt_model = pt_model
        self.pt_tokenizer = pt_tokenizer
        self.device = device

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 320,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if self.backend_type == "llama_cpp" and self.llama_model is not None:
            try:
                resp = self.llama_model.create_chat_completion(
                    messages=messages,
                    temperature=temperature,
                    top_p=0.9,
                    repeat_penalty=1.08,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
            except Exception:
                # 일부 모델/chat_template에서 json_object 문법 강제가 실패할 때 일반 JSON 요청으로 폴백
                resp = self.llama_model.create_chat_completion(
                    messages=messages,
                    temperature=temperature,
                    top_p=0.9,
                    repeat_penalty=1.08,
                    max_tokens=max_tokens,
                )
            return str(resp["choices"][0]["message"]["content"])

        if self.backend_type == "pytorch_cuda" and self.pt_model is not None and self.pt_tokenizer is not None:
            import torch

            prompt_text = self.pt_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.pt_tokenizer([prompt_text], return_tensors="pt").to(self.device)
            do_sample = temperature > 0.05
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": do_sample,
                "repetition_penalty": 1.08,
                "pad_token_id": self.pt_tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9
            with torch.no_grad():
                gen_ids = self.pt_model.generate(**inputs, **gen_kwargs)
            out_ids = gen_ids[0][inputs.input_ids.shape[1] :]
            return str(self.pt_tokenizer.decode(out_ids, skip_special_tokens=True))

        return ""

    def unload(self) -> None:
        if self.llama_model is not None:
            try:
                if hasattr(self.llama_model, "close"):
                    self.llama_model.close()
            except Exception:
                pass
        if self.pt_model is not None:
            try:
                self.pt_model.to("cpu")
            except Exception:
                pass
        self.llama_model = None
        self.pt_model = None
        self.pt_tokenizer = None


class IsochronousTranslator:
    """
    `colab_t4_train_llm.ipynb`로 파인튜닝한 영-한 더빙 LLM(GGUF / LoRA)을 최우선 로드하고,
    학습-추론 프롬프트 자동 정합, 스마트 초안 보존, 오염 후보 필터링 및
    Zero-VRAM PS-TTS v3.0 리랭커를 결합한 고품질 영-한 더빙 번역기.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config.get("stage3_translator", {})
        self.model_path = str(
            self.cfg.get("model_path", "models/qwen2.5-7b-en2ko-dubbing-v3.Q4_K_M.gguf") or ""
        )
        self.fallback_trained_gguf_paths: List[str] = list(
            self.cfg.get(
                "fallback_trained_gguf_paths",
                [
                    "models/qwen2.5-3b-en2ko-dubbing-v3.Q4_K_M.gguf",
                    "models/qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf",
                ],
            )
            or []
        )
        self.fallback_7b_path = str(self.cfg.get("fallback_7b_model_path", "") or "")
        self.auto_download_7b_gguf = bool(self.cfg.get("auto_download_7b_gguf", False))
        self.hf_7b_gguf_repo = str(
            self.cfg.get("hf_7b_gguf_repo", "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-GGUF")
        )
        self.hf_7b_gguf_file = str(
            self.cfg.get("hf_7b_gguf_file", "EXAONE-3.5-7.8B-Instruct-Q4_K_M.gguf")
        )
        self.lora_dir = str(self.cfg.get("lora_dir", "models") or "")
        self.use_lora = bool(self.cfg.get("use_lora", True))
        self.base_hf_model_id = str(
            self.cfg.get("base_hf_model_id", "Qwen/Qwen2.5-7B-Instruct")
        )
        self.n_gpu_layers = int(self.cfg.get("n_gpu_layers", -1))
        self.partial_gpu_layers_for_7b = int(self.cfg.get("partial_gpu_layers_for_7b", 22))
        self.n_ctx = int(self.cfg.get("n_ctx", 2048))
        self.two_step_chain = bool(self.cfg.get("two_step_translation_chain", True))
        self.prompt_style = str(self.cfg.get("prompt_style", "auto")).lower()
        self.skip_step2_if_draft_fits = bool(self.cfg.get("skip_step2_if_draft_fits", True))
        self.window_size = int(self.cfg.get("sliding_window_context_sentences", 2))
        self.korean_sps = float(self.cfg.get("korean_syllable_rate_per_sec", 4.9))

        # PS-TTS v3.0 다중 후보 리랭커 설정 로드 (기본값: translation_first — 의미 보존 최우선)
        ps_cfg = self.cfg.get("pstts_reranker", {})
        self.pstts_enabled = bool(ps_cfg.get("enabled", True))
        self.num_candidates = int(ps_cfg.get("num_candidates", 3)) if self.pstts_enabled else 1
        self.reranker_mode = str(ps_cfg.get("mode", "translation_first"))
        self.reranker = ZeroVRAMPSReranker(
            mode=self.reranker_mode,
            korean_sps=self.korean_sps,
        )

    def _get_total_vram_mb(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                _, total = torch.cuda.mem_get_info(0)
                return float(total) / (1024 ** 2)
        except Exception:
            pass
        return 0.0

    def _maybe_auto_download_7b_gguf(self) -> Optional[Path]:
        if not self.auto_download_7b_gguf:
            return None
        target_path = Path(self.fallback_7b_path or f"models/{self.hf_7b_gguf_file}")
        if target_path.exists():
            return target_path
        try:
            from huggingface_hub import hf_hub_download

            target_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"[Stage 3] 폴백 7B/8B 한-영 번역 모델 자동 다운로드 중: "
                f"{self.hf_7b_gguf_repo}/{self.hf_7b_gguf_file} -> {target_path.parent}"
            )
            downloaded = hf_hub_download(
                repo_id=self.hf_7b_gguf_repo,
                filename=self.hf_7b_gguf_file,
                local_dir=str(target_path.parent),
            )
            return Path(downloaded)
        except Exception as e:
            logger.warning(f"[Stage 3] 폴백 GGUF 자동 다운로드 실패: {e}")
            return None

    @staticmethod
    def _classify_gguf(p: Path, layers_for_7b: int, default_layers: int) -> tuple[Path, int, bool]:
        name_lower = p.name.lower()
        is_7b = any(tag in name_lower for tag in ("7b", "8b", "exaone"))
        is_legacy_3b = "3b" in name_lower and "dubbing" in name_lower and "v3" not in name_lower
        return p, (layers_for_7b if is_7b else default_layers), is_legacy_3b

    def _resolve_model_and_layers(self) -> tuple[Optional[Path], int, bool]:
        """
        `colab_t4_train_llm.ipynb`로 직접 파인튜닝한 모델을 최우선으로 탐색합니다.
        탐색 우선순위:
          1) `model_path`에 명시된 파인튜닝 GGUF (예: qwen2.5-7b-en2ko-dubbing-v3.Q4_K_M.gguf)
          2) `models/` 내 v3 파인튜닝 GGUF (`*en2ko-dubbing-v3*.gguf`, 7B 우선 -> 3B)
          3) `fallback_trained_gguf_paths` (구형 3B 파인튜닝 GGUF 포함, 자동 1-Step 프롬프트 매칭)
          4) `fallback_7b_model_path` 또는 (옵션 활성화 시) 자동 다운로드 폴백 모델
        """
        total_vram_mb = self._get_total_vram_mb()
        # 8GB 이상(예: Colab T4 15GB)에서는 7B/8B Q4_K_M(~4.8GB)도 전 레이어(-1) GPU 오프로딩
        layers_for_7b = -1 if total_vram_mb >= 7500.0 else self.partial_gpu_layers_for_7b

        # 1) 명시된 파인튜닝 model_path 우선 확인
        if self.model_path and Path(self.model_path).exists():
            p = Path(self.model_path)
            if p.is_file() and p.stat().st_size > 100 * 1024 * 1024:
                return self._classify_gguf(p, layers_for_7b, self.n_gpu_layers)

        # 2) models/ 디렉토리 내 v3 파인튜닝 GGUF 자동 탐색 (7B 우선 -> 3B)
        models_dir = Path("models")
        if models_dir.exists():
            for pat in ("*7b*en2ko*v3*.gguf", "*en2ko*v3*.gguf", "*en2ko*dubbing*.gguf"):
                matches = sorted(models_dir.glob(pat))
                for p in matches:
                    if p.is_file() and p.stat().st_size > 100 * 1024 * 1024:
                        return self._classify_gguf(p, layers_for_7b, self.n_gpu_layers)

        # 3) 설정된 폴백 파인튜닝 GGUF 목록 확인
        for cand_str in self.fallback_trained_gguf_paths:
            if not cand_str:
                continue
            p = Path(cand_str)
            if p.exists() and p.is_file() and p.stat().st_size > 100 * 1024 * 1024:
                return self._classify_gguf(p, layers_for_7b, self.n_gpu_layers)

        # 4) 외부 7B/8B 폴백 GGUF 확인 (파인튜닝 모델이 없을 때만)
        if self.fallback_7b_path and Path(self.fallback_7b_path).exists():
            p = Path(self.fallback_7b_path)
            if p.is_file() and p.stat().st_size > 100 * 1024 * 1024:
                return self._classify_gguf(p, layers_for_7b, self.n_gpu_layers)

        downloaded = self._maybe_auto_download_7b_gguf()
        if downloaded is not None and downloaded.exists():
            return self._classify_gguf(downloaded, layers_for_7b, self.n_gpu_layers)

        return None, self.n_gpu_layers, False

    def _resolve_lora_dir(self) -> Optional[Path]:
        """`colab_t4_train_llm.ipynb`에서 저장한 LoRA 어댑터 폴더를 탐색합니다 (v3 우선)."""
        if not self.use_lora:
            return None
        search_roots: List[Path] = []
        if self.lora_dir:
            search_roots.append(Path(self.lora_dir))
        models_dir = Path("models")
        if models_dir.exists():
            search_roots.extend(sorted(models_dir.glob("*en2ko*v3*lora*")))
            search_roots.extend(sorted(models_dir.glob("*en2ko*lora*")))
            search_roots.append(models_dir)

        for cand in search_roots:
            if (cand / "adapter_config.json").exists():
                return cand
        return None

    def _infer_base_model_from_lora(self, lora_path: Path) -> tuple[str, bool]:
        """
        LoRA `adapter_config.json`의 `base_model_name_or_path`를 읽어
        학습 당시 베이스 모델(7B vs 3B)과 레거시 1-Step 여부를 정확히 판별합니다.
        """
        base_id = self.base_hf_model_id
        is_legacy_3b = False
        cfg_file = lora_path / "adapter_config.json"
        try:
            meta = json.loads(cfg_file.read_text(encoding="utf-8"))
            raw_base = str(meta.get("base_model_name_or_path", "") or "").strip()
            if raw_base:
                # unsloth bnb-4bit 프리트레인 ID는 표준 HF Instruct 모델 ID로도 안전하게 매핑
                if "qwen2.5-7b-instruct" in raw_base.lower():
                    base_id = "Qwen/Qwen2.5-7B-Instruct"
                elif "qwen2.5-3b-instruct" in raw_base.lower():
                    base_id = "Qwen/Qwen2.5-3B-Instruct"
                    is_legacy_3b = "v3" not in str(lora_path).lower()
                else:
                    base_id = raw_base
        except Exception:
            pass
        return base_id, is_legacy_3b

    def _llama_cuda_supported(self) -> bool:
        if llama_cpp is None or Llama is None:
            return False
        try:
            return bool(llama_cpp.llama_supports_gpu_offload())
        except Exception:
            return False

    def _load_llm(self) -> Optional[_LLMBackendHandle]:
        gguf_path, gpu_layers, is_legacy_3b = self._resolve_model_and_layers()
        lora_path = self._resolve_lora_dir()

        # 1) GGUF + llama-cpp-python
        if gguf_path is not None and Llama is not None:
            cuda_ok = self._llama_cuda_supported()
            try:
                import torch
                has_cuda = torch.cuda.is_available()
            except ImportError:
                has_cuda = False

            if cuda_ok or not has_cuda:
                logger.info(
                    f"[Stage 3 | llama.cpp] GGUF LLM 로드 중: {gguf_path.name} "
                    f"(n_gpu_layers={gpu_layers if cuda_ok else 0}, cuda_offload={cuda_ok}, "
                    f"legacy_1step={is_legacy_3b}, prompt_style={self.prompt_style})"
                )
                llm = Llama(
                    model_path=str(gguf_path),
                    n_gpu_layers=gpu_layers if cuda_ok else 0,
                    n_ctx=self.n_ctx,
                    verbose=False,
                )
                VRAMGuard.log_vram("Stage3 llama.cpp GGUF Loaded")
                return _LLMBackendHandle(
                    backend_type="llama_cpp",
                    model_label=gguf_path.name,
                    is_legacy_1step_model=is_legacy_3b,
                    llama_model=llm,
                )
            else:
                logger.warning(
                    "[Stage 3] llama-cpp-python이 CPU 전용 빌드여서 PyTorch CUDA GPU 백엔드로 자동 전환합니다."
                )

        # 2) PyTorch CUDA (4-bit NF4 base_hf_model_id 또는 선택적 LoRA)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            if gguf_path is not None and lora_path is None:
                logger.info(
                    f"[Stage 3 | PyTorch CUDA] Transformers GGUF 로더로 {gguf_path.name} 적재 중..."
                )
                tokenizer = AutoTokenizer.from_pretrained(str(gguf_path.parent), gguf_file=gguf_path.name)
                model = AutoModelForCausalLM.from_pretrained(
                    str(gguf_path.parent),
                    gguf_file=gguf_path.name,
                    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                    device_map={"": str(device)} if device.type == "cuda" else None,
                )
                label = gguf_path.name
                legacy_flag = is_legacy_3b
            else:
                resolved_base_id = self.base_hf_model_id
                legacy_flag = False
                if lora_path is not None:
                    resolved_base_id, legacy_flag = self._infer_base_model_from_lora(lora_path)
                logger.info(
                    f"[Stage 3 | PyTorch CUDA] {resolved_base_id} (4-bit NF4) 로드 중"
                    + (f" + 학습 LoRA({lora_path}) 결합 (legacy_1step={legacy_flag})" if lora_path else "")
                )
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    str(lora_path) if lora_path else resolved_base_id,
                    trust_remote_code=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    resolved_base_id,
                    quantization_config=bnb_config if device.type == "cuda" else None,
                    device_map={"": str(device)} if device.type == "cuda" else None,
                    trust_remote_code=True,
                )
                if lora_path is not None:
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model, str(lora_path)).to(device)
                label = f"{resolved_base_id}+LoRA" if lora_path else resolved_base_id

            model.eval()
            VRAMGuard.log_vram("Stage3 PyTorch CUDA LLM Loaded")
            return _LLMBackendHandle(
                backend_type="pytorch_cuda",
                model_label=label,
                is_legacy_1step_model=legacy_flag,
                pt_model=model,
                pt_tokenizer=tokenizer,
                device=device,
            )
        except Exception as e:
            logger.warning(f"[Stage 3] LLM 로드 실패로 폴백 모드 동작: {e}")
            return None

    def _should_use_legacy_1step(self, llm: Optional[_LLMBackendHandle]) -> bool:
        if self.prompt_style == "legacy_1step":
            return True
        if self.prompt_style == "two_step":
            return False
        # prompt_style == "auto"
        return bool(llm is not None and llm.is_legacy_1step_model)

    @staticmethod
    def _is_clean_korean_text(text: str) -> bool:
        """한자/일본어 누출, JSON 파편, 미번역 영어 문장 여부를 검사합니다."""
        if not text or not text.strip():
            return False
        if _JSON_ARTIFACT_RE.search(text):
            return False
        if _CJK_JP_LEAK_RE.search(text):
            return False
        hangul_cnt = len(re.findall(r"[가-힣]", text))
        latin_cnt = len(re.findall(r"[A-Za-z]", text))
        if hangul_cnt == 0:
            return False
        if (hangul_cnt + latin_cnt) > 0 and (latin_cnt / float(hangul_cnt + latin_cnt)) > 0.55:
            return False
        return True

    def translate_all_batch(self, manifest: DubbingManifest) -> DubbingManifest:
        """
        [Batch Ping-Pong Pass 1]
        - 7B/8B Instruct 모델: 2-Step 문맥 번역 -> (길이 이탈 시에만/또는 다중 후보 생성) -> PS-TTS v3.0 리랭킹
        - 구형 1-Step 3B 파인튜닝 모델: 학습 프롬프트와 100% 일치하는 1-Step K-후보 생성 -> PS-TTS v3.0 리랭킹
        """
        with VRAMGuard.stage_context("Stage3_EN2KO_Batch_Translation", max_budget_mb=5500.0):
            llm = self._load_llm()
            try:
                use_legacy_1step = self._should_use_legacy_1step(llm)
                if use_legacy_1step:
                    logger.info(
                        "[Stage 3] 구형 1-Step 파인튜닝 3B 모델 감지 -> 학습 형식과 일치하는 "
                        "1-Step({\"translation\"}) 모드로 추론합니다."
                    )

                total_segs = len(manifest.segments)
                for idx, seg in enumerate(manifest.segments):
                    prev_context = [
                        f"EN: {manifest.segments[j].source_text} -> KO: {manifest.segments[j].translated_text or manifest.segments[j].draft_semantic_ko}"
                        for j in range(max(0, idx - self.window_size), idx)
                    ]
                    next_context = [
                        f"EN: {manifest.segments[j].source_text}"
                        for j in range(idx + 1, min(total_segs, idx + 1 + self.window_size))
                    ]

                    if use_legacy_1step:
                        candidates = self._translate_legacy_1step_candidates(
                            llm=llm,
                            source_en=seg.source_text,
                            topic=manifest.global_context.topic,
                            glossary=manifest.global_context.glossary,
                            target_syllables=seg.target_char_budget,
                            allowed_sec=seg.allowed_duration_sec,
                        )
                        seg.draft_semantic_ko = candidates[0] if candidates else seg.source_text
                    elif self.two_step_chain:
                        draft_ko = self._step1_translate_semantic_context(
                            llm=llm,
                            source_en=seg.source_text,
                            topic=manifest.global_context.topic,
                            glossary=manifest.global_context.glossary,
                            prev_context=prev_context,
                            next_context=next_context,
                        )
                        seg.draft_semantic_ko = draft_ko
                        draft_syl = count_korean_dubbing_syllables(draft_ko)
                        ratio_est = draft_syl / float(max(1, seg.target_char_budget))

                        # 초안이 이미 깔끔한 한국어이고 목표 발화 길이(0.82x ~ 1.15x) 안에 들어오면
                        # 불필요한 패러프레이징으로 의미가 훼손되지 않게 초안을 바로 채택 가능
                        if (
                            self.skip_step2_if_draft_fits
                            and self._is_clean_korean_text(draft_ko)
                            and (0.82 <= ratio_est <= 1.15 or seg.target_char_budget <= 10)
                        ):
                            candidates = [draft_ko]
                        else:
                            candidates = self._step2_paraphrase_to_syllable_budget(
                                llm=llm,
                                source_en=seg.source_text,
                                draft_ko=draft_ko,
                                target_syllables=seg.target_char_budget,
                                allowed_sec=seg.allowed_duration_sec,
                                glossary=manifest.global_context.glossary,
                            )
                    else:
                        draft_ko = self._step1_translate_semantic_context(
                            llm=llm,
                            source_en=seg.source_text,
                            topic=manifest.global_context.topic,
                            glossary=manifest.global_context.glossary,
                            prev_context=prev_context,
                            next_context=next_context,
                        )
                        seg.draft_semantic_ko = draft_ko
                        candidates = [draft_ko]

                    # 오염 후보 필터링 (깨끗한 후보가 하나도 없으면 draft_ko 보존)
                    clean_cands = [c for c in candidates if self._is_clean_korean_text(c)]
                    if not clean_cands:
                        clean_cands = [seg.draft_semantic_ko] if seg.draft_semantic_ko else candidates

                    seg.translation_candidates = clean_cands
                    self._apply_pstts_reranking(
                        seg=seg,
                        candidates=clean_cands,
                        glossary=manifest.global_context.glossary,
                    )
            finally:
                if llm is not None:
                    llm.unload()
                VRAMGuard.unload_model(llm, tag="Stage3 LLM Unload after Pass 1")

        manifest.current_stage = "STAGE3_TRANSLATED"
        return manifest

    def shorten_overlong_batch(
        self, manifest: DubbingManifest, overlong_segments: List[DubbingSegment]
    ) -> None:
        """
        [Batch Ping-Pong Retry Pass: 한국어 내 구어체 축약 패러프레이징 + PS-TTS v3.0 리랭킹]
        """
        if not overlong_segments:
            return

        with VRAMGuard.stage_context("Stage3_EN2KO_PingPong_Shorten", max_budget_mb=5500.0):
            llm = self._load_llm()
            try:
                use_legacy_1step = self._should_use_legacy_1step(llm)
                for seg in overlong_segments:
                    reduction_factor = max(0.65, min(0.85, 0.95 / max(seg.duration_ratio, 1.21)))
                    new_budget = max(4, int(round(seg.actual_char_count * reduction_factor)))
                    logger.info(
                        f"[EN->KO Ping-Pong 축약] Seg #{seg.segment_id} "
                        f"(기존 R={seg.duration_ratio:.2f}, 한국어 음절 {seg.actual_char_count} -> 목표 {new_budget}음절)"
                    )
                    if use_legacy_1step:
                        short_candidates = self._translate_legacy_1step_candidates(
                            llm=llm,
                            source_en=seg.source_text,
                            topic=manifest.global_context.topic,
                            glossary=manifest.global_context.glossary,
                            target_syllables=new_budget,
                            allowed_sec=round(new_budget / self.korean_sps, 2),
                        )
                    else:
                        short_candidates = self._shorten_korean_candidates(
                            llm=llm,
                            source_en=seg.source_text,
                            current_ko=seg.translated_text,
                            new_syllable_budget=new_budget,
                            glossary=manifest.global_context.glossary,
                        )

                    clean_cands = [c for c in short_candidates if self._is_clean_korean_text(c)]
                    if not clean_cands:
                        clean_cands = [seg.translated_text]

                    seg.target_char_budget = new_budget
                    seg.translation_candidates = clean_cands
                    self._apply_pstts_reranking(
                        seg=seg,
                        candidates=clean_cands,
                        glossary=manifest.global_context.glossary,
                    )
                    seg.needs_retranslation = False
            finally:
                if llm is not None:
                    llm.unload()
                VRAMGuard.unload_model(llm, tag="Stage3 LLM Unload after Shorten")

    def _apply_pstts_reranking(
        self,
        seg: DubbingSegment,
        candidates: List[str],
        glossary: Dict[str, str],
    ) -> None:
        ranked = self.reranker.rerank(
            source_en=seg.source_text,
            candidates_ko=candidates,
            allowed_duration_sec=seg.allowed_duration_sec,
            target_syllables=seg.target_char_budget,
            glossary=glossary,
            draft_semantic_ko=seg.draft_semantic_ko or None,
        )
        if not ranked:
            seg.translated_text = seg.draft_semantic_ko or seg.source_text
            seg.actual_char_count = count_korean_dubbing_syllables(seg.translated_text)
            return

        best = ranked[0]
        seg.translated_text = best.korean_text
        seg.actual_char_count = best.syllable_count
        seg.ps_iso_score = best.s_iso
        seg.ps_vowel_dtw_score = best.s_ps
        seg.ps_semantic_score = best.s_sem
        seg.ps_total_score = best.total_score

        logger.info(
            f"[Stage 3 | PS-TTS v3.0 Reranker] Seg #{seg.segment_id} 최적 후보 채택 "
            f"(Cand #{best.candidate_id}/{len(candidates)}): "
            f"\"{best.korean_text}\" ({best.syllable_count}/{seg.target_char_budget}음절 | "
            f"Total={best.total_score:.3f}, Iso={best.s_iso:.3f}, VowelDTW={best.s_ps:.3f}, Sem={best.s_sem:.3f})"
        )

    def _translate_legacy_1step_candidates(
        self,
        llm: Optional[_LLMBackendHandle],
        source_en: str,
        topic: str,
        glossary: Dict[str, str],
        target_syllables: int,
        allowed_sec: float,
    ) -> List[str]:
        """구형 1-Step 파인튜닝 3B 모델 전용 — 학습 시와 100% 동일한 프롬프트로 K개 후보를 생성합니다."""
        if llm is None:
            return [source_en]

        cands: List[str] = []
        variants = [(0, 0.2), (-2, 0.35), (2, 0.45)][: max(1, self.num_candidates)]
        for delta, temp in variants:
            b_syl = max(4, target_syllables + delta)
            user_prompt = (
                f"[강의 주제]: {topic}\n"
                f"[영-한 전문용어집]: {json.dumps(glossary, ensure_ascii=False)}\n"
                f"[허용 발화 시간]: {allowed_sec}초 (목표 한국어 발화 음절 수: {b_syl}음절)\n"
                f"[영어 원문(EN)]: {source_en}"
            )
            content = llm.chat(
                system_prompt=LEGACY_1STEP_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temp,
                max_tokens=200,
            )
            parsed = self._parse_candidates_json(content, fallback="")
            if parsed and parsed[0] and parsed[0] not in cands:
                cands.append(parsed[0])
        return cands if cands else [source_en]

    def _step1_translate_semantic_context(
        self,
        llm: Optional[_LLMBackendHandle],
        source_en: str,
        topic: str,
        glossary: Dict[str, str],
        prev_context: List[str],
        next_context: List[str],
    ) -> str:
        if llm is None:
            return source_en

        prev_block = "\n".join(prev_context) if prev_context else "(첫 문장)"
        next_block = "\n".join(next_context) if next_context else "(마지막 문장)"

        user_prompt = (
            f"[강의 주제]: {topic}\n"
            f"[영-한 전문용어집]: {json.dumps(glossary, ensure_ascii=False)}\n"
            f"[이전 문맥]:\n{prev_block}\n"
            f"[이후 영어 문맥]:\n{next_block}\n"
            f"[번역할 현재 영어 문장(EN)]: {source_en}"
        )

        # 1차 추론 후 한자 누출/미번역 등이 감지되면 저온(0.1)으로 1회 자동 재시도
        for attempt_temp in (0.25, 0.10):
            content = llm.chat(
                system_prompt=STEP1_CONTEXT_SEMANTIC_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=attempt_temp,
                max_tokens=220,
            )
            parsed = self._parse_candidates_json(content, fallback="")
            candidate = parsed[0] if parsed else ""
            if self._is_clean_korean_text(candidate):
                return candidate
            logger.warning(
                f"[Stage 3 | Step 1 품질 경고] 오염 응답 감지(temp={attempt_temp}): \"{candidate[:80]}\""
            )

        return candidate if candidate else source_en

    def _step2_paraphrase_to_syllable_budget(
        self,
        llm: Optional[_LLMBackendHandle],
        source_en: str,
        draft_ko: str,
        target_syllables: int,
        allowed_sec: float,
        glossary: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        if llm is None:
            return [draft_ko or source_en]

        draft_syllables = count_korean_dubbing_syllables(draft_ko) if draft_ko else 0
        system_prompt = STEP2_KOREAN_PARAPHRASE_SYSTEM_PROMPT.format(
            num_candidates=self.num_candidates
        )
        glossary_line = (
            f"[필수 유지 용어]: {json.dumps(glossary, ensure_ascii=False)}\n"
            if glossary
            else ""
        )
        direction_hint = (
            "초안이 길므로 중복 표현을 간결하게 압축하세요."
            if draft_syllables > target_syllables
            else "초안이 짧으므로 자연스러운 구어체 표현을 살짝 보완하세요."
        )
        user_prompt = (
            f"[영어 원문(EN)]: {source_en}\n"
            f"{glossary_line}"
            f"[1차 한국어 번역 초안(KO)]: {draft_ko} (현재 {draft_syllables}음절)\n"
            f"[허용 발화 시간]: {allowed_sec}초 -> [목표 한국어 발화 음절 수]: {target_syllables}음절 내외\n"
            f"[조율 지침]: {direction_hint}"
        )

        content = llm.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.35,
            max_tokens=360,
        )
        cands = self._parse_candidates_json(content, fallback=draft_ko or source_en)

        # 1차 문맥 초안은 항상 후보군에 포함시켜, 패러프레이징이 의미를 훼손할 경우 초안이 이기도록 안전장치 제공
        if draft_ko and self._is_clean_korean_text(draft_ko) and draft_ko not in cands:
            cands.insert(0, draft_ko)
        return cands

    def _shorten_korean_candidates(
        self,
        llm: Optional[_LLMBackendHandle],
        source_en: str,
        current_ko: str,
        new_syllable_budget: int,
        glossary: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        if llm is None:
            return [current_ko]

        glossary_line = (
            f"[필수 유지 용어]: {json.dumps(glossary, ensure_ascii=False)}\n"
            if glossary
            else ""
        )
        system_prompt = (
            "당신은 영-한 더빙 길이 보정 전문가입니다. 현재 한국어 더빙 대사가 원본 영어 발화 시간보다 너무 깁니다. "
            f"영어 원문의 핵심 의미, 전문용어, 자연스러운 한국어 강의 구어체(~합니다/~해요)는 유지하되, "
            f"불필요한 수식어와 조사를 덜어내어 한국어 발화 음절 수를 반드시 {new_syllable_budget}음절 이하로 축약한 "
            f"후보 {self.num_candidates}개를 작성하세요. 한자/일본어/영어 문장 섞기 금지. "
            "순수 JSON 형식 {\"candidates\": [\"축약후보1\", \"축약후보2\"]} 로만 응답하세요."
        )
        user_prompt = (
            f"[영어 원문(EN)]: {source_en}\n"
            f"{glossary_line}"
            f"[기존 긴 한국어 번역(KO)]: {current_ko}\n"
            f"[축약 목표 한국어 음절 수]: 최대 {new_syllable_budget}음절 이하"
        )

        content = llm.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.30,
            max_tokens=300,
        )
        return self._parse_candidates_json(content, fallback=current_ko)

    @staticmethod
    def _parse_candidates_json(raw_content: str, fallback: str) -> List[str]:
        """
        마크다운 코드펜스(```json ... ```), 앞뒤 설명 텍스트, 중첩 중괄호가 섞여 있어도
        `JSONDecoder.raw_decode`로 안전하게 candidates / draft_ko / translation을 추출합니다.
        """
        raw_str = (raw_content or "").strip()
        if not raw_str:
            return [fallback] if fallback else []

        # 마크다운 코드펜스 제거
        fence_match = re.search(r"```(?:json)?\s*(.*?)```", raw_str, re.DOTALL | re.IGNORECASE)
        if fence_match:
            raw_str = fence_match.group(1).strip()

        decoder = json.JSONDecoder()
        for idx, ch in enumerate(raw_str):
            if ch != "{":
                continue
            try:
                data, _ = decoder.raw_decode(raw_str, idx)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            if isinstance(data.get("candidates"), list):
                cands = [str(c).strip() for c in data["candidates"] if str(c).strip()]
                if cands:
                    return cands
            for key in ("draft_ko", "translation", "ko", "text"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return [val.strip()]

        # JSON 파싱 완전 실패 시, 따옴표로 감싸진 한국어 문장만 복구 시도
        quoted = [
            m.strip()
            for m in re.findall(r'"([^"\n]{2,})"', raw_str)
            if m.strip() not in ("draft_ko", "translation", "candidates", "ko", "text")
            and re.search(r"[가-힣]", m)
        ]
        if quoted:
            return quoted

        cleaned = re.sub(
            r'^[\{\"\s]*(draft_ko|translation|candidates)?[\s:\"\[]*|[\]\"\}\s]*$', "", raw_str
        ).strip()
        if cleaned and re.search(r"[가-힣]", cleaned):
            return [cleaned]
        return [fallback] if fallback else []
