from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from pstts.ps_comet_reranker import ZeroVRAMPSReranker
from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import count_korean_dubbing_syllables
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

STEP1_CONTEXT_SEMANTIC_SYSTEM_PROMPT = (
    "당신은 영어(EN) 강의 및 인터뷰 영상을 한국어(KO)로 옮기는 전문 방송 번역가입니다.\n"
    "앞뒤 영어 문맥과 전문용어집을 참고하여, 현재 영어 문장을 가장 자연스럽고 이해하기 쉬운 "
    "'한국어 강의/발표 구어체(~합니다, ~입니다, ~살펴보겠습니다)'로 번역하세요.\n"
    "[핵심 규칙]\n"
    "1. 영어 어순(SVO)에 끌려가는 어색한 직역투('~에 의해', '그것은 ~이다')를 절대 쓰지 마세요.\n"
    "2. 앞뒤 문맥과 자연스럽게 이어지도록 대명사(it, they, this)가 가리키는 대상을 명확히 살려 번역하세요.\n"
    "3. 반드시 JSON 형식 {\"draft_ko\": \"자연스러운 한국어 구어체 번역문\"} 으로만 응답하세요."
)

STEP2_KOREAN_PARAPHRASE_SYSTEM_PROMPT = (
    "당신은 한국어 더빙 대본 윤문 및 길이 조율 전문가입니다.\n"
    "제시된 [1차 한국어 번역 초안]의 핵심 의미와 자연스러운 강의 구어체(~합니다/~해요)를 완벽히 유지하면서, "
    "실제 성우가 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(target_syllables, ±12%)에 정확히 맞도록 다듬은 "
    "{num_candidates}개의 한국어 구어체 후보 문장을 작성하세요.\n"
    "[핵심 규칙]\n"
    "1. 초안이 목표 음절 수보다 길면 불필요한 수식어와 조사를 간결하게 줄이고, 짧으면 자연스러운 연결어를 보완하세요.\n"
    "2. 각 후보는 어휘 선택, 쉼표(호흡) 위치, 모음 어감을 조금씩 다르게 구성하세요.\n"
    "3. 반드시 JSON 형식 {{\"candidates\": [\"후보1\", \"후보2\", \"후보3\"]}} 로만 응답하세요."
)


class IsochronousTranslator:

    """2-Step 슬라이딩 윈도우 문맥 번역과 Zero-VRAM PS-TTS 리랭커를 결합한 영-한 더빙 번역기입니다."""
    def __init__(self, config: Dict[str, Any]) -> None:
        """LLM 모델 경로, 레이어 오프로딩 수, 슬라이딩 윈도우 크기 및 PS-TTS 리랭커를 초기화합니다."""
        self.cfg = config.get("stage3_translator", {})
        self.model_path = self.cfg.get(
            "model_path", "models/qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf"
        )
        self.fallback_7b_path = self.cfg.get(
            "fallback_7b_model_path", "models/exaone-3.5-7.8b-instruct.Q4_K_M.gguf"
        )
        self.n_gpu_layers = int(self.cfg.get("n_gpu_layers", -1))
        self.partial_gpu_layers_for_7b = int(self.cfg.get("partial_gpu_layers_for_7b", 22))
        self.n_ctx = int(self.cfg.get("n_ctx", 2048))
        self.two_step_chain = bool(self.cfg.get("two_step_translation_chain", True))
        self.window_size = int(self.cfg.get("sliding_window_context_sentences", 2))
        self.korean_sps = float(self.cfg.get("korean_syllable_rate_per_sec", 4.9))

        ps_cfg = self.cfg.get("pstts_reranker", {})
        self.pstts_enabled = bool(ps_cfg.get("enabled", True))
        self.num_candidates = int(ps_cfg.get("num_candidates", 3)) if self.pstts_enabled else 1
        self.reranker_mode = ps_cfg.get("mode", "closeup_interview")
        self.reranker = ZeroVRAMPSReranker(
            mode=self.reranker_mode,
            korean_sps=self.korean_sps,
        )

    def _resolve_model_and_layers(self) -> tuple[str, int]:
        """7B/8B 모델 존재 시 부분 GPU 오프로딩 레이어 수를, 3B 모델 사용 시 전 레이어 GPU 오프로딩을 반환합니다."""
        if self.fallback_7b_path and Path(self.fallback_7b_path).exists():
            return self.fallback_7b_path, self.partial_gpu_layers_for_7b
        if any(tag in self.model_path.lower() for tag in ("7b", "8b", "exaone")):
            return self.model_path, self.partial_gpu_layers_for_7b
        return self.model_path, self.n_gpu_layers

    def _load_llm(self) -> Any:
        """GGUF 모델 파일 존재 여부를 확인하고 llama.cpp 모델을 메모리에 로드합니다."""
        if Llama is None:
            logger.warning("llama-cpp-python이 설치되지 않아 폴백 모드로 동작합니다.")
            return None
        resolved_path, gpu_layers = self._resolve_model_and_layers()
        if not Path(resolved_path).exists():
            logger.warning(
                f"[Stage 3] GGUF 모델 파일을 찾을 수 없습니다: {resolved_path} -> 폴백 모드로 동작합니다."
            )
            return None
        logger.info(
            f"[Stage 3 | EN->KO v2.1] GGUF LLM 로드 중: {resolved_path} "
            f"(n_gpu_layers={gpu_layers}, n_ctx={self.n_ctx}, 2-StepChain={self.two_step_chain}, "
            f"PS-TTS Reranker={self.pstts_enabled}, K={self.num_candidates})"
        )
        llm = Llama(
            model_path=resolved_path,
            n_gpu_layers=gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False,
        )
        VRAMGuard.log_vram("Stage3 EN->KO GGUF Loaded")
        return llm

    def translate_all_batch(self, manifest: DubbingManifest) -> DubbingManifest:
        """전체 세그먼트에 대해 2-Step 문맥 번역 및 다중 후보 생성 후 PS-TTS 리랭킹으로 최적 대사를 확정합니다."""
        with VRAMGuard.stage_context("Stage3_EN2KO_2Step_Batch_Translation", max_budget_mb=2750.0):
            llm = self._load_llm()
            try:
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

                    if self.two_step_chain:
                        draft_ko = self._step1_translate_semantic_context(
                            llm=llm,
                            source_en=seg.source_text,
                            topic=manifest.global_context.topic,
                            glossary=manifest.global_context.glossary,
                            prev_context=prev_context,
                            next_context=next_context,
                        )
                        seg.draft_semantic_ko = draft_ko

                        candidates = self._step2_paraphrase_to_syllable_budget(
                            llm=llm,
                            source_en=seg.source_text,
                            draft_ko=draft_ko,
                            target_syllables=seg.target_char_budget,
                            allowed_sec=seg.allowed_duration_sec,
                        )
                    else:
                        candidates = self._step2_paraphrase_to_syllable_budget(
                            llm=llm,
                            source_en=seg.source_text,
                            draft_ko="",
                            target_syllables=seg.target_char_budget,
                            allowed_sec=seg.allowed_duration_sec,
                        )

                    seg.translation_candidates = candidates
                    self._apply_pstts_reranking(
                        seg=seg,
                        candidates=candidates,
                        glossary=manifest.global_context.glossary,
                    )
            finally:
                VRAMGuard.unload_model(llm, tag="Stage3 LLM Unload after Pass 1")
                llm = None
                VRAMGuard.clear_vram(tag="Stage3 LLM Scope Released")

        manifest.current_stage = "STAGE3_TRANSLATED"
        return manifest

    def shorten_overlong_batch(
        self, manifest: DubbingManifest, overlong_segments: List[DubbingSegment]
    ) -> None:
        """합성 길이가 허용 시간을 초과한 세그먼트들만 모아 축소된 음절 예산으로 재번역 및 리랭킹을 수행합니다."""
        if not overlong_segments:
            return

        with VRAMGuard.stage_context("Stage3_EN2KO_PingPong_Shorten", max_budget_mb=2750.0):
            llm = self._load_llm()
            try:
                for seg in overlong_segments:
                    reduction_factor = max(0.65, min(0.85, 0.95 / max(seg.duration_ratio, 1.21)))
                    new_budget = max(4, int(round(seg.actual_char_count * reduction_factor)))
                    logger.info(
                        f"[EN->KO Ping-Pong 축약] Seg #{seg.segment_id} "
                        f"(기존 R={seg.duration_ratio:.2f}, 한국어 음절 {seg.actual_char_count} -> 목표 {new_budget}음절)"
                    )
                    short_candidates = self._shorten_korean_candidates(
                        llm=llm,
                        source_en=seg.source_text,
                        current_ko=seg.translated_text,
                        new_syllable_budget=new_budget,
                    )
                    seg.target_char_budget = new_budget
                    seg.translation_candidates = short_candidates
                    self._apply_pstts_reranking(
                        seg=seg,
                        candidates=short_candidates,
                        glossary=manifest.global_context.glossary,
                    )
                    seg.needs_retranslation = False
            finally:
                VRAMGuard.unload_model(llm, tag="Stage3 LLM Unload after Shorten")
                llm = None
                VRAMGuard.clear_vram(tag="Stage3 LLM Shorten Scope Released")

    def _apply_pstts_reranking(
        self,
        seg: DubbingSegment,
        candidates: List[str],
        glossary: Dict[str, str],
    ) -> None:
        """생성된 한국어 후보군을 ZeroVRAMPSReranker로 평가하여 1위 대사와 세부 점수를 세그먼트에 기록합니다."""
        ranked = self.reranker.rerank(
            source_en=seg.source_text,
            candidates_ko=candidates,
            allowed_duration_sec=seg.allowed_duration_sec,
            target_syllables=seg.target_char_budget,
            glossary=glossary,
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
            f"[Stage 3 | PS-TTS Reranker] Seg #{seg.segment_id} 최적 후보 채택 (Cand #{best.candidate_id}/{len(candidates)}): "
            f"\"{best.korean_text}\" ({best.syllable_count}/{seg.target_char_budget}음절 | "
            f"Total={best.total_score:.3f}, Iso={best.s_iso:.3f}, VowelDTW={best.s_ps:.3f}, Sem={best.s_sem:.3f})"
        )

    def _step1_translate_semantic_context(
        self,
        llm: Any,
        source_en: str,
        topic: str,
        glossary: Dict[str, str],
        prev_context: List[str],
        next_context: List[str],
    ) -> str:
        """앞뒤 문맥과 전문용어집을 반영하여 글자 수 제약 없이 자연스러운 1차 한국어 구어체 초안을 생성합니다."""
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

        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": STEP1_CONTEXT_SEMANTIC_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=256,
            response_format={"type": "json_object"},
        )
        content = resp["choices"][0]["message"]["content"]
        try:
            data = json.loads(content)
            if isinstance(data.get("draft_ko"), str) and data["draft_ko"].strip():
                return data["draft_ko"].strip()
        except Exception:
            pass
        return self._parse_candidates_json(content, fallback=source_en)[0]

    def _step2_paraphrase_to_syllable_budget(
        self,
        llm: Any,
        source_en: str,
        draft_ko: str,
        target_syllables: int,
        allowed_sec: float,
    ) -> List[str]:
        """1차 한국어 초안을 바탕으로 목표 발화 음절 수에 맞춘 K개의 구어체 패러프레이징 후보 리스트를 생성합니다."""
        if llm is None:
            return [draft_ko or source_en]

        draft_syllables = count_korean_dubbing_syllables(draft_ko) if draft_ko else 0
        system_prompt = STEP2_KOREAN_PARAPHRASE_SYSTEM_PROMPT.format(
            num_candidates=self.num_candidates
        )
        user_prompt = (
            f"[영어 원문(EN)]: {source_en}\n"
            f"[1차 한국어 번역 초안(KO)]: {draft_ko} (현재 {draft_syllables}음절)\n"
            f"[허용 발화 시간]: {allowed_sec}초 -> [목표 한국어 발화 음절 수]: {target_syllables}음절 내외"
        )

        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=384,
            response_format={"type": "json_object"},
        )
        content = resp["choices"][0]["message"]["content"]
        cands = self._parse_candidates_json(content, fallback=draft_ko or source_en)

        if draft_ko and abs(draft_syllables - target_syllables) <= max(2, int(target_syllables * 0.12)):
            if draft_ko not in cands:
                cands.insert(0, draft_ko)
        return cands

    def _shorten_korean_candidates(
        self,
        llm: Any,
        source_en: str,
        current_ko: str,
        new_syllable_budget: int,
    ) -> List[str]:
        """길이 초과 세그먼트의 기존 번역을 목표 축약 음절 수 이하의 간결한 구어체 후보들로 재작성합니다."""
        if llm is None:
            return [current_ko]

        system_prompt = (
            "당신은 영-한 더빙 길이 보정 전문가입니다. 현재 한국어 더빙 대사가 원본 영어 발화 시간보다 너무 깁니다. "
            f"영어 원문의 핵심 의미와 자연스러운 한국어 강의 구어체(~합니다/~해요)는 유지하되, "
            f"불필요한 수식어와 조사를 덜어내어 한국어 발화 음절 수를 반드시 {new_syllable_budget}음절 이하로 축약한 "
            f"후보 {self.num_candidates}개를 작성하세요. "
            "JSON 형식 {\"candidates\": [\"축약후보1\", \"축약후보2\"]} 로만 응답하세요."
        )
        user_prompt = (
            f"[영어 원문(EN)]: {source_en}\n"
            f"[기존 긴 한국어 번역(KO)]: {current_ko}\n"
            f"[축약 목표 한국어 음절 수]: 최대 {new_syllable_budget}음절 이하"
        )

        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.35,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        content = resp["choices"][0]["message"]["content"]
        return self._parse_candidates_json(content, fallback=current_ko)

    @staticmethod
    def _parse_candidates_json(raw_content: str, fallback: str) -> List[str]:
        """LLM의 JSON 출력 문자열에서 후보 리스트 또는 단일 번역문을 안전하게 파싱합니다."""
        try:
            data = json.loads(raw_content)
            if isinstance(data.get("candidates"), list):
                cands = [str(c).strip() for c in data["candidates"] if str(c).strip()]
                if cands:
                    return cands
            if isinstance(data.get("translation"), str) and data["translation"].strip():
                return [data["translation"].strip()]
        except Exception:
            pass
        cleaned = raw_content.strip()
        return [cleaned] if cleaned else [fallback]
