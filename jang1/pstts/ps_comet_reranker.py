"""
Zero-VRAM PS-Comet Multi-Candidate Reranker (100% CPU, 0MB GPU VRAM, v3.0).
GIST·AunionAI의 PS-TTS / PS-Comet 논문(arXiv:2604.09111v4)의 다목적 최적화 함수를
4GB VRAM 로컬 추론 환경에 맞게 경량화하여 K개의 한국어 번역 후보 중 최적의 1개를 선정합니다.

결합 목적 함수:
    Score(k) = alpha * S_iso(k) + beta * S_ps(k) + gamma * S_sem(k)

[v3.0 번역 품질 개선 패치]
- 의미 보존(`S_sem`) 가중치를 최우선으로 상향 (`translation_first`: 0.35 / 0.10 / 0.55)하여
  단순 모음 DTW 점수가 자연스러운 의미 번역을 밀어내는 역전 현상을 방지합니다.
- Step 1 문맥 번역 초안(`draft_semantic_ko`)과의 의미 정합도(어간 + 문자 2-gram 보존율)를
  `S_sem`에 반영하고, 용어집·숫자가 없는 문장에서 해당 항목이 무조건 1.0 만점으로
  점수를 부풀리던 버그를 동적 가중치 재정규화로 수정했습니다.
- 미번역 영어 잔존, 한자/일본어 누출(Qwen 계열 대표 오류), JSON 파편 포함 후보에 강한 페널티를 부여합니다.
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


_CJK_JP_LEAK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u31f0-\u31ff]")
_JSON_ARTIFACT_RE = re.compile(r'[\{\}\[\]]|"(draft_ko|translation|candidates)"')


@dataclass
class CandidateScore:
    """개별 한국어 더빙 후보 문장에 대한 다목적 평가 리포트."""
    candidate_id: int
    korean_text: str
    syllable_count: int
    target_syllables: int
    s_iso: float               # ① 발화 길이(Isochrony) 및 문장 내 호흡점(Pause) 일치 점수 [0~1]
    s_ps: float                # ② 영-한 모음 개구도/원순성 DTW 입모양 동기화 점수 [0~1]
    s_sem: float               # ③ 초안 의미 정합도 + 용어집/숫자 보존 + 언어 정상성 점수 [0~1]
    total_score: float         # 가중 합산 최종 점수 (alpha*S_iso + beta*S_ps + gamma*S_sem)
    vowel_sequence_ko: str = ""
    pause_ratio_ko: Optional[float] = None
    matched_glossary_terms: List[str] = field(default_factory=list)


class ZeroVRAMPSReranker:
    """
    4GB VRAM을 전혀 소모하지 않고(100% CPU) K개의 한국어 번역 후보 중에서
    [의미 충실도(S_sem) + 발화 길이/호흡(S_iso) + 모음 입모양 DTW(S_ps)]가 가장 뛰어난 후보를 선정합니다.
    """

    # 도메인별 가중치 프리셋 (alpha=S_iso, beta=S_ps, gamma=S_sem)
    PRESETS = {
        "translation_first": (0.35, 0.10, 0.55),  # 번역 자연스러움 & 의미 보존 최우선 (v3.0 기본 권장)
        "lecture_slide": (0.38, 0.10, 0.52),      # 슬라이드/화면 중심 강의 (의미 + 발화 길이 중심)
        "balanced": (0.38, 0.15, 0.47),           # 균형 모드
        "closeup_interview": (0.35, 0.22, 0.43),  # 클로즈업 인터뷰 (모음 DTW 비중 보강하되 의미 우선 유지)
    }

    def __init__(
        self,
        mode: str = "translation_first",
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        korean_sps: float = 4.9,
    ) -> None:
        preset_a, preset_b, preset_g = self.PRESETS.get(mode, self.PRESETS["translation_first"])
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
        draft_semantic_ko: Optional[str] = None,
    ) -> List[CandidateScore]:
        """
        영어 원문과 K개의 한국어 번역 후보 리스트를 받아 총점(total_score) 내림차순으로 정렬하여 반환합니다.
        리스트의 첫 번째 원소(`results[0]`)가 최종 채택된 최적의 더빙 대사입니다.
        """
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

            # 1. 등시성(Isochrony) 및 내부 호흡점(Sub-pause) 일치도 점수 (S_iso)
            s_iso, ko_pause_ratio = self._score_isochrony_and_pause(
                ko_text=ko_clean,
                syl_count=syl_count,
                target_syllables=target_syllables,
                src_pause_ratio=source_pause_ratio,
            )

            # 2. 영-한 모음 2D 조음 공간 DTW 입모양 동기화 점수 (S_ps)
            s_ps, _, _ = compute_vowel_dtw_similarity(v_en, v_ko)

            # 3. 초안 의미 정합도 + 전문용어/숫자 보존 + 언어 정상성 점수 (S_sem)
            s_sem, matched_terms = self._score_semantic_preservation(
                source_en=source_en,
                ko_text=ko_clean,
                glossary=glossary,
                consensus_tokens=consensus_tokens,
                draft_semantic_ko=draft_semantic_ko,
            )

            # 심각한 언어 오염(미번역 영어/한자 누출/JSON 파편) 시 전체 점수에 직접 페널티
            sanity_mult = self._language_sanity_multiplier(ko_clean)
            total = (
                self.alpha * s_iso
                + self.beta * s_ps
                + self.gamma * s_sem
            ) * sanity_mult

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
        # 허용 오차(±15%) 안쪽은 완만하게 평가하고, 지나치게 길거나(1.2x+) 지나치게 짧은(0.6x-) 경우 감점
        if syl_count > target_syllables * 1.18:
            length_score = max(0.0, 1.0 - 1.35 * rel_error)
        elif syl_count < target_syllables * 0.60:
            length_score = max(0.0, 1.0 - 1.25 * rel_error)
        else:
            length_score = max(0.0, 1.0 - 0.85 * rel_error)

        ko_pause_ratio = self._estimate_text_pause_ratio(ko_text, is_korean=True)
        if src_pause_ratio is not None and ko_pause_ratio is not None:
            pause_score = max(0.0, 1.0 - abs(src_pause_ratio - ko_pause_ratio))
            s_iso = 0.80 * length_score + 0.20 * pause_score
        elif src_pause_ratio is not None and ko_pause_ratio is None:
            s_iso = 0.90 * length_score
        else:
            s_iso = length_score

        return s_iso, ko_pause_ratio

    @staticmethod
    def _estimate_text_pause_ratio(text: str, is_korean: bool = False) -> Optional[float]:
        """문장 내 쉼표(`,`, `;`, `—`)가 위치한 상대적 발화 지점 비율(0.0 ~ 1.0)을 반환합니다."""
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
        """
        MBR(Minimum Bayes Risk) 디코딩 원리를 응용하여, K개의 후보 번역문들이 공통으로 포함하는
        2글자 이상 한국어 핵심 어간(명사/동사 어근)의 등장 빈도 가중치를 추출합니다.
        """
        freq: Dict[str, int] = {}
        n_cands = max(1, len(candidates_ko))
        for cand in candidates_ko:
            words = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", cand))
            for w in words:
                stem = w[:2]
                freq[stem] = freq.get(stem, 0) + 1
        return {k: v / float(n_cands) for k, v in freq.items()}

    @staticmethod
    def _korean_bigrams(text: str) -> set[str]:
        chars = "".join(re.findall(r"[가-힣A-Za-z0-9]", text.lower()))
        if len(chars) < 2:
            return {chars} if chars else set()
        return {chars[i : i + 2] for i in range(len(chars) - 1)}

    @classmethod
    def _draft_anchor_retention_score(cls, draft_ko: str, cand_ko: str) -> float:
        """
        Step 1의 무제약 문맥 초안(`draft_ko`)과 후보(`cand_ko`) 간의 핵심 의미 보존도를
        (어간 재현율 60% + 문자 2-gram F1 40%)로 계산합니다.
        """
        draft_stems = {w[:2] for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", draft_ko.lower())}
        cand_stems = {w[:2] for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", cand_ko.lower())}
        if draft_stems:
            stem_recall = len(draft_stems & cand_stems) / float(len(draft_stems))
        else:
            stem_recall = 1.0

        d_bg = cls._korean_bigrams(draft_ko)
        c_bg = cls._korean_bigrams(cand_ko)
        if d_bg and c_bg:
            overlap = len(d_bg & c_bg)
            prec = overlap / float(len(c_bg))
            rec = overlap / float(len(d_bg))
            bg_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            bg_f1 = 0.5

        return min(1.0, max(0.0, 0.60 * stem_recall + 0.40 * bg_f1))

    @staticmethod
    def _language_sanity_multiplier(ko_text: str) -> float:
        """
        한국어 더빙 대본으로서 치명적인 오류(미번역 영어 문장, 한자/일본어 누출, JSON 파편)를 감지해
        점수 배율(0.15 ~ 1.0)을 반환합니다.
        """
        if not ko_text or not ko_text.strip():
            return 0.1
        mult = 1.0
        # JSON 껍데기 잔존 감점
        if _JSON_ARTIFACT_RE.search(ko_text):
            mult *= 0.25
        # 한자/히라가나/가타카나 누출 감점 (Qwen 소형 모델의 대표 오류)
        if _CJK_JP_LEAK_RE.search(ko_text):
            mult *= 0.35

        hangul_cnt = len(re.findall(r"[가-힣]", ko_text))
        latin_cnt = len(re.findall(r"[A-Za-z]", ko_text))
        total_alpha = hangul_cnt + latin_cnt
        if hangul_cnt == 0:
            mult *= 0.15
        elif total_alpha > 0 and (latin_cnt / float(total_alpha)) > 0.55:
            # 기술 약어(GPU, API 등) 수준을 넘어 영어 문장이 그대로 남은 경우 강한 감점
            mult *= 0.35
        return max(0.1, mult)

    @classmethod
    def _score_semantic_preservation(
        cls,
        source_en: str,
        ko_text: str,
        glossary: Dict[str, str],
        consensus_tokens: Dict[str, float],
        draft_semantic_ko: Optional[str] = None,
    ) -> tuple[float, List[str]]:
        """
        [Zero-VRAM PS-Comet v3.0 동적 가중 의미 스코어러]
        존재하는 시그널(용어집/숫자/초안 정합도/MBR 합의도/구어체 자연스러움)에 대해서만
        동적으로 가중치를 재정규화하여, 용어집이 비어 있을 때 오역 후보가 만점을 받는 문제를 제거합니다.
        """
        components: List[tuple[float, float]] = []  # (weight, score)

        # 1) 전문용어(Glossary) 보존율 (원문에 해당 용어가 있을 때만 활성화)
        src_lower = source_en.lower()
        required_terms = [
            ko_term
            for en_term, ko_term in glossary.items()
            if re.search(
                rf"(?<![a-z0-9]){re.escape(en_term.lower())}(?![a-z0-9])",
                src_lower,
            )
        ]
        matched_terms = [t for t in required_terms if t.lower() in ko_text.lower()]
        if required_terms:
            glossary_score = len(matched_terms) / float(len(required_terms))
            components.append((0.35, glossary_score))

        # 2) 숫자 보존율 (원문에 숫자가 있을 때만 활성화)
        src_numbers = re.findall(r"\d+(?:\.\d+)?", source_en)
        if src_numbers:
            matched_nums = sum(1 for num in src_numbers if num in ko_text)
            number_score = matched_nums / float(len(src_numbers))
            components.append((0.20, number_score))

        # 3) Step 1 무제약 문맥 초안(`draft_semantic_ko`)과의 의미 정합도
        if draft_semantic_ko and draft_semantic_ko.strip():
            anchor_score = cls._draft_anchor_retention_score(draft_semantic_ko, ko_text)
            components.append((0.40, anchor_score))

        # 4) 후보 간 핵심 의미 어간 합의도 (MBR Consensus)
        cand_stems = {w[:2] for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", ko_text)}
        if cand_stems and consensus_tokens:
            mbr_score = sum(consensus_tokens.get(st, 0.0) for st in cand_stems) / float(
                len(cand_stems)
            )
            mbr_score = min(1.0, mbr_score * 1.25)
            components.append((0.25, mbr_score))

        # 5) 한국어 강의 구어체 종결어미 자연스러움 평가
        stripped = ko_text.rstrip()
        if stripped.endswith(
            ("니다.", "니다!", "해요.", "해요!", "볼게요.", "보죠.", "까요?", "세요.", "세요!", "거예요.", "있죠.", "되죠.", "네요.")
        ):
            style_score = 1.0
        elif stripped.endswith(("다.", "음.", "됨.", "함.")):
            style_score = 0.60
        else:
            style_score = 0.82
        components.append((0.15, style_score))

        total_w = sum(w for w, _ in components)
        s_sem = sum(w * sc for w, sc in components) / max(total_w, 1e-6)
        s_sem *= cls._language_sanity_multiplier(ko_text)
        return min(1.0, max(0.0, s_sem)), matched_terms
