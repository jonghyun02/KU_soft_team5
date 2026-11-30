"""
PS-TTS (Phonetic Synchronization in Text-to-Speech) Prototype Package.
Reference: Hong, Song et al. (GIST & AunionAI), arXiv:2604.09111v4
"""

from pstts.phonetic_dtw import (
    VowelViseme,
    extract_english_vowels,
    extract_korean_vowels,
    compute_vowel_dtw_similarity,
)
from pstts.ps_comet_reranker import (
    CandidateScore,
    ZeroVRAMPSReranker,
)

__all__ = [
    "VowelViseme",
    "extract_english_vowels",
    "extract_korean_vowels",
    "compute_vowel_dtw_similarity",
    "CandidateScore",
    "ZeroVRAMPSReranker",
]
