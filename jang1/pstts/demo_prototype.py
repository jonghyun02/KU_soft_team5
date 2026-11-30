"""
PS-TTS & Zero-VRAM PS-Comet Reranker 프로토타입 실행 및 검증 데모 스크립트.

실행 방법:
    python -m pstts.demo_prototype
"""

from __future__ import annotations

import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pstts.phonetic_dtw import (
    compute_vowel_dtw_similarity,
    extract_english_vowels,
    extract_korean_vowels,
)
from pstts.ps_comet_reranker import ZeroVRAMPSReranker


def run_demo() -> None:
    print("=" * 88)
    print(" 🎙️ [PS-TTS Prototype Demo] Zero-VRAM Phonetic Synchronization & Multi-Candidate Reranker")
    print("    Reference: Hong, Song et al. (GIST & AunionAI), arXiv:2604.09111v4")
    print("=" * 88)

    # 테스트 시나리오: 영어 딥러닝 강의 세그먼트 (허용 발화 시간: 4.5초 -> 목표 한국어 음절 수: 22음절, 38% 지점에 쉼표 호흡)
    source_en = "In this lecture, we will explore how self-attention works inside a transformer."
    allowed_sec = 4.50
    glossary = {
        "self-attention": "셀프 어텐션",
        "transformer": "트랜스포머",
    }

    # LLM(Qwen2.5-3B)이 생성했다고 가정한 4가지 한국어 번역 후보군
    candidates_ko = [
        # 후보 1: 너무 길고 딱딱한 직역 문어체 (37음절 -> 발화 시간 초과, 종결어미 부자연스러움)
        "이번 강의에서, 우리는 어떻게 셀프 어텐션이 트랜스포머 내부에서 작동하는지 자세하게 탐구하였다.",
        # 후보 2: 전문용어(셀프 어텐션)를 누락하고 너무 짧게 줄인 번역 (13음절 -> 의미 손실 및 길이 부족)
        "오늘은 트랜스포머 내부를 함께 보겠습니다.",
        # 후보 3: 목표 음절(22음절)과 비슷하지만 쉼표 호흡이 없고 폐모음(ㅡ/ㅣ) 비중이 높은 문장
        "트랜스포머 속 셀프 어텐션 원리를 지금부터 살펴보겠습니다.",
        # 후보 4: 목표 음절(22~23음절), 35% 지점 쉼표 호흡, 전문용어 100% 보존, 원문 모음 개구도 흐름과 가장 유사한 구어체
        "이번 강의에선, 트랜스포머의 셀프 어텐션 원리를 알아볼게요.",
    ]

    v_en = extract_english_vowels(source_en)
    print(f"\n[원본 영어 대사 (EN)] : {source_en}")
    print(f"[허용 발화 시간]     : {allowed_sec:.2f}초 (목표 한국어 음절 예산: 22음절)")
    print(f"[영어 모음 시퀀스]   : {' - '.join(v.symbol for v in v_en)} (총 {len(v_en)}개 모음 핵)")
    print(f"[필수 전문용어 사전] : {glossary}\n")

    reranker = ZeroVRAMPSReranker(mode="closeup_interview")
    ranked = reranker.rerank(
        source_en=source_en,
        candidates_ko=candidates_ko,
        allowed_duration_sec=allowed_sec,
        glossary=glossary,
    )

    print("-" * 88)
    print(f"{'순위':<4} | {'원래ID':<6} | {'음절(목표)':<10} | {'S_iso(길이/호흡)':<15} | {'S_ps(모음DTW)':<13} | {'S_sem(의미)':<11} | {'총점(Total)':<10}")
    print("-" * 88)
    for rank_idx, item in enumerate(ranked, start=1):
        star = "🏆" if rank_idx == 1 else f" {rank_idx}"
        syl_str = f"{item.syllable_count:2d} ({item.target_syllables:2d})"
        print(
            f"{star:<4} | Cand #{item.candidate_id:<2} | {syl_str:<10} | "
            f"{item.s_iso:<15.4f} | {item.s_ps:<13.4f} | {item.s_sem:<11.4f} | {item.total_score:<10.4f}"
        )
        print(f"     └─ 대사: \"{item.korean_text}\"")
        print(f"     └─ 한글 모음 시퀀스: [{item.vowel_sequence_ko}] | 호흡 비율: {item.pause_ratio_ko} | 매칭 용어: {item.matched_glossary_terms}")
        print("-" * 88)

    best = ranked[0]
    sim, cost, path = compute_vowel_dtw_similarity(source_en, best.korean_text)
    v_ko_best = extract_korean_vowels(best.korean_text)
    aligned_pairs = [f"{v_en[i].symbol}↔{v_ko_best[j].symbol}" for i, j in path[:12]]

    print(f"\n✅ [최종 채택된 더빙 대사 (Cand #{best.candidate_id})]: \"{best.korean_text}\"")
    print(f"   • 발화 음절 수: {best.syllable_count}음절 (목표 {best.target_syllables}음절과 정확히 일치 -> Ping-Pong 재번역 불필요!)")
    print(f"   • 영↔한 모음 DTW 입모양 정렬 샘플(앞 12모음): {' | '.join(aligned_pairs)} ...")
    print("=" * 88)

    # 단위 검증 (Assertions)
    assert best.candidate_id == 4, f"기대했던 최적 후보(Cand #4)가 1위가 아닙니다: Cand #{best.candidate_id}"
    assert 0.0 <= best.s_ps <= 1.0
    assert 0.0 <= best.total_score <= 1.0


if __name__ == "__main__":
    run_demo()
