"""
Zero-VRAM PS-Comet Multi-Candidate Reranker (100% CPU, 0MB GPU VRAM).
GIST·AunionAI의 PS-TTS / PS-Comet 논문(arXiv:2604.09111v4)의 다목적 최적화 함수를
4GB VRAM 로컬 추론 환경에 맞게 경량화하여 K개의 한국어 번역 후보 중 최적의 1개를 선정합니다.

결합 목적 함수:
    Score(k) = alpha * S_iso(k) + beta * S_ps(k) + gamma * S_sem(k)
"""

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
    """개별 한국어 더빙 후보 문장에 대한 다목적 평가 리포트."""
    candidate_id: int
    korean_text: str
    syllable_count: int
    target_syllables: int
    s_iso: float               # ① 발화 길이(Isochrony) 및 문장 내 호흡점(Pause) 일치 점수 [0~1]
    s_ps: float                # ② 영-한 모음 개구도/원순성 DTW 입모양 동기화 점수 [0~1]
    s_sem: float               # ③ 전문용어(Glossary)/숫자 보존 및 어휘 의미 보존 점수 [0~1]
    total_score: float         # 가중 합산 최종 점수 (alpha*S_iso + beta*S_ps + gamma*S_sem)
    vowel_sequence_ko: str = ""
    pause_ratio_ko: Optional[float] = None
    matched_glossary_terms: List[str] = field(default_factory=list)


class ZeroVRAMPSReranker:
    """
    4GB VRAM을 전혀 소모하지 않고(100% CPU) K개의 한국어 번역 후보 중에서
    [발화 길이/호흡(S_iso) + 모음 입모양 DTW(S_ps) + 의미 보존(S_sem)]이 가장 뛰어난 후보를 선정합니다.
    """

    # 도메인별 가중치 프리셋
    PRESETS = {
        "lecture_slide": (0.50, 0.15, 0.35),     # 슬라이드/화면 중심 강의 (길이/호흡 및 의미 정확도 최우선)
        "closeup_interview": (0.40, 0.35, 0.25), # 인물 얼굴 클로즈업 인터뷰 (모음 DTW 입모양 비중 강화)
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
        """
        영어 원문과 K개의 한국어 번역 후보 리스트를 받아 총점(total_score) 내림차순으로 정렬하여 반환합니다.
        리스트의 첫 번째 원소(`results[0]`)가 최종 채택된 최적의 더빙 대사입니다.
        """
        if not candidates_ko:
            return []

        if target_syllables is None or target_syllables <= 0:
            target_syllables = max(4, int(round(allowed_duration_sec * self.korean_sps)))

        # 영어 원문에서 호흡점(쉼표 등) 비율이 명시되지 않은 경우 텍스트 문장부호에서 자동 추정
        if source_pause_ratio is None:
            source_pause_ratio = self._estimate_text_pause_ratio(source_en)

        v_en = extract_english_vowels(source_en)
        glossary = glossary or {}

        # 후보군 전체에서 공통 핵심 어절(Content Morphemes) 추출 (Self-Consensus Semantic Scoring용)
        consensus_tokens = self._build_consensus_vocabulary(candidates_ko)

        scored_list: List[CandidateScore] = []
        for idx, ko_text in enumerate(candidates_ko):
            ko_clean = ko_text.strip()
            syl_count = count_korean_dubbing_syllables(ko_clean)
            v_ko = extract_korean_vowels(ko_clean)

            # 1. 등시성(Isochrony) 및 내부 호흡점(Sub-pause) 일치도 점수 (S_iso)
            s_iso, ko_pause_ratio = self._score_isochrony_and_pause(
                ko_text=ko_clean,
                syl_count=syl_count,
                target_syllables=target_syllables,
                src_pause_ratio=source_pause_ratio,
            )

            # 2. 영-한 모음 2D 조음 공간 DTW 입모양 동기화 점수 (S_ps)
            s_ps, _, _ = compute_vowel_dtw_similarity(v_en, v_ko)

            # 3. 전문용어(Glossary), 숫자 데이터 보존 및 의미 합의도 점수 (S_sem)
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
        """
        전체 발화 음절 수 오차율과 문장 내부 쉼표(,) 호흡 위치 일치도를 결합해 S_iso를 계산합니다.
        """
        rel_error = abs(syl_count - target_syllables) / float(max(1, target_syllables))
        # 목표 음절 수에서 벗어날수록 감점 (특히 길이가 초과될 때 더 강한 페널티 부여)
        if syl_count > target_syllables * 1.15:
            length_score = max(0.0, 1.0 - 1.35 * rel_error)
        else:
            length_score = max(0.0, 1.0 - rel_error)

        ko_pause_ratio = self._estimate_text_pause_ratio(ko_text, is_korean=True)
        if src_pause_ratio is not None and ko_pause_ratio is not None:
            pause_score = max(0.0, 1.0 - abs(src_pause_ratio - ko_pause_ratio))
            s_iso = 0.75 * length_score + 0.25 * pause_score
        elif src_pause_ratio is not None and ko_pause_ratio is None:
            # 원문에는 뚜렷한 호흡(쉼표)이 있는데 번역 후보에 호흡점이 없으면 소폭 감점
            s_iso = 0.85 * length_score
        else:
            s_iso = length_score

        return s_iso, ko_pause_ratio

    @staticmethod
    def _estimate_text_pause_ratio(text: str, is_korean: bool = False) -> Optional[float]:
        """문장 내 쉼표(`,`, `;`, `—`)가 위치한 상대적 발화 지점 비율(0.0 ~ 1.0)을 반환합니다."""
        match = re.search(r"[,;—\-]", text)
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
        """
        MBR(Minimum Bayes Risk) 디코딩 원리를 응용하여, K개의 후보 번역문들이 공통으로 포함하는
        2글자 이상 한국어 핵심 어간(명사/동사 어근)의 등장 빈도 가중치를 추출합니다.
        """
        freq: Dict[str, int] = {}
        n_cands = max(1, len(candidates_ko))
        for cand in candidates_ko:
            words = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", cand))
            for w in words:
                stem = w[:2]  # 한국어 조사/어미 변화를 흡수하기 위해 앞 2음절 어간 추출
                freq[stem] = freq.get(stem, 0) + 1
        return {k: v / float(n_cands) for k, v in freq.items()}

    @staticmethod
    def _score_semantic_preservation(
        source_en: str,
        ko_text: str,
        glossary: Dict[str, str],
        consensus_tokens: Dict[str, float],
    ) -> tuple[float, List[str]]:
        """
        [Zero-VRAM PS-Comet 경량 의미 스코어러]
        1) 영어 원문에 등장한 전문용어(Glossary)가 한국어 후보에 정확히 반영되었는지 검사
        2) 영어 원문의 아라비아 숫자가 누락 없이 보존되었는지 검사
        3) 다중 후보 간 핵심 어간 합의도(MBR Consensus Score) 및 구어체 어미 자연스러움 평가
        """
        src_lower = source_en.lower()
        required_terms = [
            ko_term for en_term, ko_term in glossary.items() if en_term.lower() in src_lower
        ]
        matched_terms = [t for t in required_terms if t in ko_text]
        if required_terms:
            glossary_score = len(matched_terms) / float(len(required_terms))
        else:
            glossary_score = 1.0

        # 숫자 보존율 검사
        src_numbers = re.findall(r"\d+(?:\.\d+)?", source_en)
        if src_numbers:
            matched_nums = sum(1 for num in src_numbers if num in ko_text)
            number_score = matched_nums / float(len(src_numbers))
        else:
            number_score = 1.0

        # 후보 간 핵심 의미 어간 합의도 (MBR Consensus)
        cand_stems = {w[:2] for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", ko_text)}
        if cand_stems and consensus_tokens:
            mbr_score = sum(consensus_tokens.get(st, 0.0) for st in cand_stems) / float(
                len(cand_stems)
            )
            mbr_score = min(1.0, mbr_score * 1.35)
        else:
            mbr_score = 0.8

        # 한국어 강의 구어체 종결어미 보너스 (딱딱한 문어체 '~하였다', '~이다' 감점)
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
