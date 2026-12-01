"""WhisperX JSON 로딩 + 누락 타임스탬프 보간."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .schema import Word

JsonLike = Union[str, Path, dict]


def _load_json(src: JsonLike) -> dict:
    if isinstance(src, dict):
        return src
    return json.loads(Path(src).read_text(encoding="utf-8"))


def load_whisperx(src: JsonLike) -> tuple[list[Word], str]:
    """WhisperX `align()` 결과(segments[].words[])를 평탄화된 단어 리스트로.

    WhisperX는 숫자/기호 같은 토큰에 start/end를 못 붙이는 경우가 있어서
    세그먼트 경계와 이웃 단어 시간으로 균등 보간한다.
    """
    data = _load_json(src)
    language = data.get("language", "en")
    words: list[Word] = []

    for seg in data.get("segments", []):
        seg_start = float(seg.get("start", words[-1].end if words else 0.0))
        seg_end = float(seg.get("end", seg_start))
        raw = seg.get("words") or []
        if not raw:  # 단어 정렬이 없는 세그먼트 → 텍스트를 공백 기준으로 균등 분배
            toks = seg.get("text", "").split()
            raw = [{"word": t} for t in toks]

        seg_words: list[Word | None] = []
        texts: list[str] = []
        for w in raw:
            text = (w.get("word") or w.get("text") or "").strip()
            if not text:
                continue
            texts.append(text)
            if "start" in w and "end" in w and w["start"] is not None and w["end"] is not None:
                seg_words.append(Word(text, float(w["start"]), float(w["end"]), float(w.get("score", 1.0))))
            else:
                seg_words.append(None)

        # 누락 구간 보간
        k = 0
        while k < len(seg_words):
            if seg_words[k] is not None:
                k += 1
                continue
            run_start = k
            while k < len(seg_words) and seg_words[k] is None:
                k += 1
            left = seg_words[run_start - 1].end if run_start > 0 else seg_start
            right = seg_words[k].start if k < len(seg_words) else seg_end
            if right < left:
                right = left
            n = k - run_start
            step = (right - left) / n if n else 0.0
            for r in range(n):
                idx = run_start + r
                seg_words[idx] = Word(texts[idx], left + r * step, left + (r + 1) * step,
                                      score=0.0, interpolated=True)

        words.extend(w for w in seg_words if w is not None)

    words.sort(key=lambda w: w.start)
    # 겹침 정리(정렬 오류로 이전 단어 end가 다음 start를 넘는 경우)
    for a, b in zip(words, words[1:]):
        if a.end > b.start:
            a.end = max(a.start, b.start)
    return words, language


def join_words(words: list[Word]) -> str:
    out = ""
    for w in words:
        t = w.text
        if out and not t[:1] in ",.!?;:%)'\"" and not out.endswith(("(", "\"")):
            out += " "
        out += t
    return out.strip()
