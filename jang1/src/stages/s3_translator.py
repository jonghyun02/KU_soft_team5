"""
Stage 3: 영어(EN) -> 한국어(KO) 전용 4GB VRAM 최적화 길이 제약 번역기 & PS-TTS 다중 후보 리랭커 통합 모듈.
- llama-cpp-python을 통해 ~1.95GB GGUF 모델을 단독 로드 [Peak VRAM ~2.35GB]
- 각 영어 세그먼트마다 K개(기본 3개)의 한국어 구어체 패러프레이징 후보를 생성한 뒤,
  GPU VRAM을 전혀 쓰지 않는 CPU 기반 `ZeroVRAMPSReranker`(arXiv:2604.09111v4)를 통해
  [발화 길이/호흡(S_iso) + 영-한 모음 입모양 DTW(S_ps) + 의미 보존(S_sem)] 최고점 후보 1개를 자동 채택합니다.
- 작업 완료 즉시 모델을 언로드하여 Stage 4 TTS에 VRAM을 양보합니다.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from pstts.ps_comet_reranker import ZeroVRAMPSReranker
from src.schema import DubbingManifest, DubbingSegment
from src.utils.audio_metrics import count_korean_dubbing_syllables
from src.utils.vram_manager import VRAMGuard

logger = logging.getLogger(__name__)

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None  # type: ignore

EN_TO_KO_MULTI_CANDIDATE_SYSTEM_PROMPT = (
    "당신은 영어(EN) 강의 및 인터뷰 영상을 한국어(KO)로 더빙하는 전문 더빙 작가입니다. "
    "눈으로 읽는 자막이 아니라 성우가 입으로 자연스럽게 발화할 '한국어 구어체 더빙 대본' 후보들을 작성하세요.\n"
    "[핵심 규칙]\n"
    "1. 어조: 자연스러운 한국어 강의/설명 구어체('~합니다', '~입니다', '~알아볼게요', '~살펴보죠')를 사용하고 번역투를 피하세요.\n"
    "2. 발화 음절 수 엄수: 실제 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(target_syllables, ±15%) 내외가 되도록 조절하세요.\n"
    "3. 다중 후보 생성: 의미는 동일하되 어휘, 문장 호흡(쉼표 위치), 모음 어감을 조금씩 달리한 {num_candidates}개의 한국어 후보 문장을 생성하세요.\n"
    "4. 출력 형식: 반드시 JSON 형식 {{\"candidates\": [\"후보1\", \"후보2\", \"후보3\"]}} 로만 응답하세요."
)


class IsochronousTranslator:
    """
    영어(EN) 원문을 목표 한국어 발화 음절 수 예산에 맞춰 K개의 후보로 번역하고,
    Zero-VRAM PS-Comet Reranker로 최적의 입모양·호흡·의미 후보 1개를 선정합니다.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config.get("stage3_translator", {})
        self.model_path = self.cfg.get(
            "model_path", "models/qwen2.5-3b-en2ko-dubbing.Q4_K_M.gguf"
        )
        self.n_gpu_layers = int(self.cfg.get("n_gpu_layers", -1))
        self.n_ctx = int(self.cfg.get("n_ctx", 2048))
        self.korean_sps = float(self.cfg.get("korean_syllable_rate_per_sec", 4.9))

        # PS-TTS 다중 후보 리랭커 설정 로드
        ps_cfg = self.cfg.get("pstts_reranker", {})
        self.pstts_enabled = bool(ps_cfg.get("enabled", True))
        self.num_candidates = int(ps_cfg.get("num_candidates", 3)) if self.pstts_enabled else 1
        self.reranker_mode = ps_cfg.get("mode", "closeup_interview")
        self.reranker = ZeroVRAMPSReranker(
            mode=self.reranker_mode,
            korean_sps=self.korean_sps,
        )

    def _load_llm(self) -> Any:
        if Llama is None:
            logger.warning("llama-cpp-python이 설치되지 않아 폴백 모드로 동작합니다.")
            return None
        logger.info(
            f"[Stage 3 | EN->KO] GGUF LLM 로드 중: {self.model_path} "
            f"(n_ctx={self.n_ctx}, PS-TTS Reranker={self.pstts_enabled}, K={self.num_candidates})"
        )
        llm = Llama(
            model_path=self.model_path,
            n_gpu_layers=self.n_gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False,
        )
        VRAMGuard.log_vram("Qwen2.5-3B EN->KO GGUF Loaded")
        return llm

    def translate_all_batch(self, manifest: DubbingManifest) -> DubbingManifest:
        """
        [Batch Ping-Pong Pass 1: EN -> KO + PS-TTS Multi-Candidate Reranking]
        1) LLM만 단독으로 4GB VRAM에 올려 세그먼트별로 K개의 한국어 후보 문장을 일괄 생성
        2) LLM을 즉시 언로드(VRAM 0GB)한 뒤, CPU에서 ZeroVRAMPSReranker로 최고점 후보 1개 선정
        """
        with VRAMGuard.stage_context("Stage3_EN2KO_Batch_Translation", max_budget_mb=2600.0):
            llm = self._load_llm()
            try:
                for idx, seg in enumerate(manifest.segments):
                    prev_en = manifest.segments[idx - 1].source_text if idx > 0 else ""
                    prev_ko = manifest.segments[idx - 1].translated_text if idx > 0 else ""

                    candidates = self._generate_ko_candidates(
                        llm=llm,
                        source_en=seg.source_text,
                        target_syllables=seg.target_char_budget,
                        allowed_sec=seg.allowed_duration_sec,
                        topic=manifest.global_context.topic,
                        glossary=manifest.global_context.glossary,
                        prev_en=prev_en,
                        prev_ko=prev_ko,
                    )
                    seg.translation_candidates = candidates
                    self._apply_pstts_reranking(
                        seg=seg,
                        candidates=candidates,
                        glossary=manifest.global_context.glossary,
                    )
            finally:
                VRAMGuard.unload_model(llm, tag="Qwen2.5-3B EN->KO Unload after Pass 1")

        manifest.current_stage = "STAGE3_TRANSLATED"
        return manifest

    def shorten_overlong_batch(
        self, manifest: DubbingManifest, overlong_segments: List[DubbingSegment]
    ) -> None:
        """
        [Batch Ping-Pong Retry Pass: EN -> KO 한국어 축약 재번역 + PS-TTS 리랭킹]
        Stage 4 한국어 TTS 합성 결과 허용 시간을 초과한(R > 1.20) 세그먼트들만 모아서
        LLM을 다시 단독 로드한 뒤 축약 후보 K개를 뽑고 PS-TTS 리랭커로 최적 축약본을 선정합니다.
        """
        if not overlong_segments:
            return

        with VRAMGuard.stage_context("Stage3_EN2KO_PingPong_Shorten", max_budget_mb=2600.0):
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
                VRAMGuard.unload_model(llm, tag="Qwen2.5-3B EN->KO Unload after Shorten")

    def _apply_pstts_reranking(
        self,
        seg: DubbingSegment,
        candidates: List[str],
        glossary: Dict[str, str],
    ) -> None:
        """CPU 기반 ZeroVRAMPSReranker로 K개 후보를 평가하여 1위 후보와 세부 점수를 세그먼트에 저장합니다."""
        ranked = self.reranker.rerank(
            source_en=seg.source_text,
            candidates_ko=candidates,
            allowed_duration_sec=seg.allowed_duration_sec,
            target_syllables=seg.target_char_budget,
            glossary=glossary,
        )
        if not ranked:
            seg.translated_text = seg.source_text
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

    def _generate_ko_candidates(
        self,
        llm: Any,
        source_en: str,
        target_syllables: int,
        allowed_sec: float,
        topic: str,
        glossary: Dict[str, str],
        prev_en: str = "",
        prev_ko: str = "",
    ) -> List[str]:
        if llm is None:
            return [source_en]

        context_block = ""
        if prev_en and prev_ko:
            context_block = f"[직전 문맥 참고] EN: {prev_en} -> KO: {prev_ko}\n"

        system_prompt = EN_TO_KO_MULTI_CANDIDATE_SYSTEM_PROMPT.format(
            num_candidates=self.num_candidates
        )
        user_prompt = (
            f"[강의 주제]: {topic}\n"
            f"[영-한 전문용어집]: {json.dumps(glossary, ensure_ascii=False)}\n"
            f"{context_block}"
            f"[허용 발화 시간]: {allowed_sec}초 (목표 한국어 발화 음절 수: {target_syllables}음절)\n"
            f"[영어 원문(EN)]: {source_en}"
        )

        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.45,
            max_tokens=384,
            response_format={"type": "json_object"},
        )
        content = resp["choices"][0]["message"]["content"]
        return self._parse_candidates_json(content, fallback=source_en)

    def _shorten_korean_candidates(
        self,
        llm: Any,
        source_en: str,
        current_ko: str,
        new_syllable_budget: int,
    ) -> List[str]:
        if llm is None:
            return [current_ko]

        system_prompt = (
            "당신은 영-한 더빙 길이 보정 전문가입니다. 현재 한국어 더빙 대사가 원본 영어 발화 시간보다 너무 깁니다. "
            f"영어 원문의 핵심 의미와 자연스러운 한국어 강의 구어체(~합니다/~해요)는 유지하되, "
            f"한국어 발화 음절 수를 반드시 {new_syllable_budget}음절 이하로 축약한 후보 {self.num_candidates}개를 작성하세요. "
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
        """LLM JSON 응답에서 candidates 리스트(또는 단일 translation 문자열)를 안전하게 파싱합니다."""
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
