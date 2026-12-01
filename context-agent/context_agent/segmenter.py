"""단어열 → 더빙 유닛(번역·TTS·립싱크의 기본 단위) 분할.

1) 문장 끝(.?!) 또는 긴 쉼(long_pause)에서 1차 분할
2) max_unit 초과 유닛은 내부 쉼 > 쉼표 > 접속사 앞 순으로 점수 매겨 재귀 분할
3) min_unit 미만 유닛은 쉼이 더 짧은 쪽 이웃과 병합
"""
from __future__ import annotations

import re

from .schema import AgentConfig, Pause, Word

SENT_END = re.compile(r"[.?!…][\"'”’)\]]*$")
CLAUSE_END = re.compile(r"[,;:—–][\"'”’)\]]*$")
CONJ = {"and", "but", "so", "because", "which", "that", "when", "where", "while",
        "if", "or", "then", "although", "though", "who", "since", "until"}

Span = tuple[int, int]


def _dur(words: list[Word], s: Span) -> float:
    return words[s[1]].end - words[s[0]].start


def _gap(words: list[Word], pauses: dict[int, Pause], k: int) -> float:
    p = pauses.get(k)
    return p.dur if p else max(0.0, words[k + 1].start - words[k].end)


def _split_long(words, pauses, s: Span, cfg: AgentConfig) -> list[Span]:
    i, j = s
    total = _dur(words, s)
    if total <= cfg.max_unit or i == j:
        return [s]

    def best(min_side: float):
        best_k, best_score = None, float("-inf")
        for k in range(i, j):
            left = words[k].end - words[i].start
            right = words[j].end - words[k + 1].start
            if left < min_side or right < min_side:
                continue
            nxt = re.sub(r"\W", "", words[k + 1].text.lower())
            score = (3.0 * _gap(words, pauses, k)
                     + (1.0 if CLAUSE_END.search(words[k].text) else 0.0)
                     + (0.3 if nxt in CONJ else 0.0)
                     - 1.0 * abs(left - right) / total)
            if score > best_score:
                best_k, best_score = k, score
        return best_k

    k = best(cfg.min_unit)
    if k is None:
        k = best(0.0)
    if k is None:
        return [s]
    return _split_long(words, pauses, (i, k), cfg) + _split_long(words, pauses, (k + 1, j), cfg)


def _merge_short(words, pauses, spans: list[Span], cfg: AgentConfig) -> list[Span]:
    spans = list(spans)
    changed = True
    while changed and len(spans) > 1:
        changed = False
        for idx, s in enumerate(spans):
            if _dur(words, s) >= cfg.min_unit:
                continue
            options = []
            if idx > 0:
                m = (spans[idx - 1][0], s[1])
                if _dur(words, m) <= cfg.max_unit:
                    options.append((_gap(words, pauses, s[0] - 1), idx - 1, m))
            if idx < len(spans) - 1:
                m = (s[0], spans[idx + 1][1])
                if _dur(words, m) <= cfg.max_unit:
                    options.append((_gap(words, pauses, s[1]), idx, m))
            if not options:
                continue
            _, at, merged = min(options, key=lambda o: o[0])
            spans[at:at + 2] = [merged]
            changed = True
            break
    return spans


def segment(words: list[Word], pauses: dict[int, Pause], cfg: AgentConfig) -> list[Span]:
    n = len(words)
    if n == 0:
        return []
    spans, start = [], 0
    for i in range(n - 1):
        p = pauses.get(i)
        if SENT_END.search(words[i].text) or (p is not None and p.dur >= cfg.long_pause):
            spans.append((start, i))
            start = i + 1
    spans.append((start, n - 1))

    out: list[Span] = []
    for s in spans:
        out.extend(_split_long(words, pauses, s, cfg))
    return _merge_short(words, pauses, out, cfg)
