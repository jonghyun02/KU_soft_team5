from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pstts.phonetic_dtw import (
    compute_vowel_dtw_similarity,
    extract_english_vowels,
    extract_korean_vowels,
)
from src.utils.audio_metrics import count_korean_dubbing_syllables


@dataclass
class CandidateScore:
    """개별 한국어 번역 후보의 음절 수 및 등시성(S_iso)·입모양(S_ps)·의미 보존(S_sem)·총점 평가 결과를 담는 데이터클래스입니다."""
    candidate_id: int
    korean_text: str
    syllable_count: int
    target_syllables: int
    s_iso: float
    s_ps: float
    s_sem: float
    total_score: float
    vowel_sequence_ko: str = ""
    pause_ratio_ko: Optional[float] = None
    matched_glossary_terms: List[str] = field(default_factory=list)


class ZeroVRAMPSReranker:

    """GPU VRAM 소모 없이 길이·호흡, 영-한 모음 DTW, 전문용어·의미 합의도를 결합해 최적 더빙 대사를 선정하는 리랭커입니다."""
    PRESETS = {
        "lecture_slide": (0.50, 0.15, 0.35),
        "closeup_interview": (0.40, 0.35, 0.25),
        "balanced": (0.45, 0.25, 0.30),
    }

    def __init__(
        self,
        mode: str = "closeup_interview",
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        korean_sps: float = 4.9,
    ) -> None:
        """영상 도메인 모드 프리셋 또는 사용자 지정 가중치(alpha, beta, gamma)와 발화 속도를 설정합니다."""
        preset_a, preset_b, preset_g = self.PRESETS.get(mode, self.PRESETS["balanced"])
        self.alpha = alpha if alpha is not None else preset_a
        self.beta = beta if beta is not None else preset_b
        self.gamma = gamma if gamma is not None else preset_g
        self.korean_sps = korean_sps

    def rerank(
        self,
        source_en: str,
        candidates_ko: List[str],
        allowed_duration_sec: float,
        target_syllables: Optional[int] = None,
        source_pause_ratio: Optional[float] = None,
        glossary: Optional[Dict[str, str]] = None,
    ) -> List[CandidateScore]:
        """K개의 한국어 후보 문장을 다목적 점수로 평가하여 총점 내림차순 리스트를 반환합니다."""
        if not candidates_ko:
            return []

        if target_syllables is None or target_syllables <= 0:
            target_syllables = max(4, int(round(allowed_duration_sec * self.korean_sps)))

        if source_pause_ratio is None:
            source_pause_ratio = self._estimate_text_pause_ratio(source_en)

        v_en = extract_english_vowels(source_en)
        glossary = glossary or {}

        consensus_tokens = self._build_consensus_vocabulary(candidates_ko)

        scored_list: List[CandidateScore] = []
        for idx, ko_text in enumerate(candidates_ko):
            ko_clean = ko_text.strip()
            syl_count = count_korean_dubbing_syllables(ko_clean)
            v_ko = extract_korean_vowels(ko_clean)

            s_iso, ko_pause_ratio = self._score_isochrony_and_pause(
                ko_text=ko_clean,
                syl_count=syl_count,
                target_syllables=target_syllables,
                src_pause_ratio=source_pause_ratio,
            )

            s_ps, _, _ = compute_vowel_dtw_similarity(v_en, v_ko)

            s_sem, matched_terms = self._score_semantic_preservation(
                source_en=source_en,
                ko_text=ko_clean,
                glossary=glossary,
                consensus_tokens=consensus_tokens,
            )

            total = (
                self.alpha * s_iso
                + self.beta * s_ps
                + self.gamma * s_sem
            )

            scored_list.append(
                CandidateScore(
                    candidate_id=idx + 1,
                    korean_text=ko_clean,
                    syllable_count=syl_count,
                    target_syllables=target_syllables,
                    s_iso=round(s_iso, 4),
                    s_ps=round(s_ps, 4),
                    s_sem=round(s_sem, 4),
                    total_score=round(total, 4),
                    vowel_sequence_ko="".join(v.symbol for v in v_ko),
                    pause_ratio_ko=ko_pause_ratio,
                    matched_glossary_terms=matched_terms,
                )
            )

        scored_list.sort(key=lambda x: x.total_score, reverse=True)
        return scored_list

    def _score_isochrony_and_pause(
        self,
        ko_text: str,
        syl_count: int,
        target_syllables: int,
        src_pause_ratio: Optional[float],
    ) -> tuple[float, Optional[float]]:
        """목표 음절 수 오차율과 문장 내 쉼표 호흡 위치 비율 일치도를 결합해 등시성 점수(S_iso)를 산출합니다."""
        rel_error = abs(syl_count - target_syllables) / float(max(1, target_syllables))
        if syl_count > target_syllables * 1.15:
            length_score = max(0.0, 1.0 - 1.35 * rel_error)
        else:
            length_score = max(0.0, 1.0 - rel_error)

        ko_pause_ratio = self._estimate_text_pause_ratio(ko_text, is_korean=True)
        if src_pause_ratio is not None and ko_pause_ratio is not None:
            pause_score = max(0.0, 1.0 - abs(src_pause_ratio - ko_pause_ratio))
            s_iso = 0.75 * length_score + 0.25 * pause_score
        elif src_pause_ratio is not None and ko_pause_ratio is None:
            s_iso = 0.85 * length_score
        else:
            s_iso = length_score

        return s_iso, ko_pause_ratio

    @staticmethod
    def _estimate_text_pause_ratio(text: str, is_korean: bool = False) -> Optional[float]:
        """복합어 하이픈을 제외한 실제 문장 내 호흡 부호(쉼표, 세미콜론, 대시)의 상대적 발화 위치 비율을 추정합니다."""
        match = re.search(r"[,;—]|\s-\s", text)
        if not match:
            return None
        prefix = text[: match.start()].strip()
        if not prefix:
            return None

        if is_korean:
            total_u = max(1, count_korean_dubbing_syllables(text))
            prefix_u = count_korean_dubbing_syllables(prefix)
        else:
            total_u = max(1, len(text))
            prefix_u = len(prefix)
        return round(prefix_u / float(total_u), 3)

    @staticmethod
    def _build_consensus_vocabulary(candidates_ko: List[str]) -> Dict[str, float]:
        """후보군 전체에서 공통으로 등장하는 2음절 핵심 어간의 상대 빈도 사전(MBR 합의도용)을 구축합니다."""
        freq: Dict[str, int] = {}
        n_cands = max(1, len(candidates_ko))
        for cand in candidates_ko:
            words = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", cand))
            for w in words:
                stem = w[:2]
                freq[stem] = freq.get(stem, 0) + 1
        return {k: v / float(n_cands) for k, v in freq.items()}

    @staticmethod
    def _score_semantic_preservation(
        source_en: str,
        ko_text: str,
        glossary: Dict[str, str],
        consensus_tokens: Dict[str, float],
    ) -> tuple[float, List[str]]:
        """단어 경계 기반 전문용어·숫자 보존율, 후보 간 어간 합의도, 구어체 종결어미 점수를 합산해 의미 점수(S_sem)를 계산합니다."""
        src_lower = source_en.lower()
        required_terms = [
            ko_term
            for en_term, ko_term in glossary.items()
            if re.search(
                rf"(?<![a-z0-9]){re.escape(en_term.lower())}(?![a-z0-9])",
                src_lower,
            )
        ]
        matched_terms = [t for t in required_terms if t in ko_text]
        if required_terms:
            glossary_score = len(matched_terms) / float(len(required_terms))
        else:
            glossary_score = 1.0

        src_numbers = re.findall(r"\d+(?:\.\d+)?", source_en)
        if src_numbers:
            matched_nums = sum(1 for num in src_numbers if num in ko_text)
            number_score = matched_nums / float(len(src_numbers))
        else:
            number_score = 1.0

        cand_stems = {w[:2] for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", ko_text)}
        if cand_stems and consensus_tokens:
            mbr_score = sum(consensus_tokens.get(st, 0.0) for st in cand_stems) / float(
                len(cand_stems)
            )
            mbr_score = min(1.0, mbr_score * 1.35)
        else:
            mbr_score = 0.8

        if ko_text.endswith(("니다.", "니다!", "해요.", "볼게요.", "보죠.", "까요?", "세요.")):
            style_score = 1.0
        elif ko_text.endswith(("다.", "음.", "됨.")):
            style_score = 0.65
        else:
            style_score = 0.85

        s_sem = (
            0.40 * glossary_score
            + 0.20 * number_score
            + 0.25 * mbr_score
            + 0.15 * style_score
        )
        return min(1.0, max(0.0, s_sem)), matched_terms
