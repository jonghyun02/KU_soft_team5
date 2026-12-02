"""Context Agent: 전사(WhisperX) + 입술 판정(InsightFace) + 보컬 stem 을 합쳐
Dubbing-aware MT 가 바로 쓸 수 있는 유닛별 컨텍스트 JSON 을 만든다.

    ctx = ContextAgent().run("whisperx.json", face="face.json", vocals="vocals.wav")
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from .face import load_face
from .pauses import detect_pauses, energy_vad
from .schema import AgentConfig, Pause, Word
from .segmenter import SENT_END, segment
from .timing import budget, en_syllables
from .transcript import join_words, load_whisperx

LLM = Callable[[str], str]  # prompt -> 응답 텍스트 (아무 LLM 이나 연결)

_STOP_CAPS = {"I", "I'm", "I've", "I'll", "I'd", "OK", "Okay"}


class ContextAgent:
    def __init__(self, cfg: Optional[AgentConfig] = None, llm: Optional[LLM] = None):
        self.cfg = cfg or AgentConfig()
        self.llm = llm

    # ------------------------------------------------------------------ run
    def run(self, transcript, face=None, vocals=None, vocals_sr: Optional[int] = None) -> dict:
        cfg = self.cfg
        words, language = load_whisperx(transcript)
        if not words:
            raise ValueError("전사 결과에 단어가 없습니다")

        vad = energy_vad(vocals, cfg, sr=vocals_sr) if vocals is not None else None
        pauses = detect_pauses(words, cfg, vad)
        spans = segment(words, pauses, cfg)
        track = load_face(face, cfg)

        # 화자 전체 속도(음절/초, 쉼 제외)
        tot_syl = sum(en_syllables(w.text) for w in words)
        tot_speech = sum(self._net_speech(words, pauses, s) for s in spans)
        speaker_rate = tot_syl / tot_speech if tot_speech > 0 else cfg.en_base_rate

        units = [self._build_unit(k, s, words, pauses, track, speaker_rate) for k, s in enumerate(spans)]
        self._attach_neighbors(units)

        global_ctx = self._global_context(words, units, speaker_rate)
        if self.llm is not None:
            global_ctx.update(self._llm_enrich(global_ctx["full_text"], global_ctx["glossary"]))

        return {
            "version": "1.0",
            "language": {"source": language, "target": "ko"},
            "inputs": {
                "transcript": True,
                "face": track is not None,
                "vocals_vad": vad is not None,
            },
            "global": global_ctx,
            "face_timeline": track.intervals() if track is not None else [],
            "units": units,
            "config": cfg.to_dict(),
        }

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _internal_pauses(pauses: dict[int, Pause], s) -> list[Pause]:
        return [pauses[k] for k in range(s[0], s[1]) if k in pauses]

    def _net_speech(self, words: list[Word], pauses, s) -> float:
        window = words[s[1]].end - words[s[0]].start
        return max(0.05, window - sum(p.dur for p in self._internal_pauses(pauses, s)))

    def _build_unit(self, uid, s, words, pauses, track, speaker_rate) -> dict:
        cfg = self.cfg
        i, j = s
        ws = words[i:j + 1]
        start, end = ws[0].start, ws[-1].end
        inner = self._internal_pauses(pauses, s)
        net = self._net_speech(words, pauses, s)
        syl = sum(en_syllables(w.text) for w in ws)
        local_rate = syl / net

        fstats = track.stats(start, end, cfg) if track is not None else None
        mode = fstats.mode if fstats else "unknown"
        timing = budget(net, end - start, local_rate, speaker_rate, mode, cfg)

        # 내부 쉼 기준 프레이즈 청크: MT 가 같은 위치에 " / " 를 넣어 TTS 쉼을 맞추게 함
        chunks, cs = [], i
        cut_points = [p.after_idx for p in inner] + [j]
        for cut in cut_points:
            cw = words[cs:cut + 1]
            c_net = cw[-1].end - cw[0].start
            c_syl = sum(en_syllables(w.text) for w in cw)
            chunks.append({
                "text": join_words(cw),
                "start": round(cw[0].start, 3),
                "end": round(cw[-1].end, 3),
                "src_syllables": c_syl,
                "ko_syllables_ideal": max(1, round(c_net * timing["ko_rate_sps"])),
            })
            cs = cut + 1

        prev_p = pauses.get(i - 1) if i > 0 else None
        next_p = pauses.get(j)
        low_conf = [w.text for w in ws if w.interpolated or w.score < 0.4]

        return {
            "id": uid,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "net_speech": round(net, 3),
            "source_text": join_words(ws),
            "sentence_complete": bool(SENT_END.search(ws[-1].text)),
            "words": [{"w": w.text, "s": round(w.start, 3), "e": round(w.end, 3),
                       **({"interp": True} if w.interpolated else {})} for w in ws],
            "src_syllables": syl,
            "src_rate_sps": round(local_rate, 2),
            "pause_before": round(prev_p.dur, 3) if prev_p else 0.0,
            "pause_after": round(next_p.dur, 3) if next_p else 0.0,
            "internal_pauses": [{"after_word": p.after_idx - i, "start": round(p.start, 3),
                                 "end": round(p.end, 3), "dur": round(p.dur, 3),
                                 "strength": p.strength(cfg.long_pause), "source": p.source}
                                for p in inner],
            "chunks": chunks,
            "face": {
                "mode": mode,
                **({"full_ratio": fstats.full_ratio, "partial_ratio": fstats.partial_ratio,
                    "off_ratio": fstats.off_ratio, "frames": fstats.n_frames} if fstats else {}),
            },
            "lipsync": {
                "apply": mode in ("full", "partial"),
                "priority": {"full": "strict", "partial": "loose"}.get(mode, "none" if mode == "off" else "loose"),
            },
            "timing": timing,
            "low_confidence_words": low_conf,
        }

    def _attach_neighbors(self, units: list[dict]) -> None:
        w = self.cfg.context_window
        for k, u in enumerate(units):
            u["context"] = {
                "prev": [x["source_text"] for x in units[max(0, k - w):k]],
                "next": [x["source_text"] for x in units[k + 1:k + 1 + w]],
            }

    def _global_context(self, words: list[Word], units: list[dict], speaker_rate: float) -> dict:
        # 용어 후보: 문장 첫 단어가 아닌 대문자 시작 연속어, 약어, 숫자+단위
        cand = Counter()
        run: list[str] = []
        sent_start = True
        for w in words:
            tok = re.sub(r"^[\"'“‘(]+|[\"'”’),.?!;:]+$", "", w.text)
            is_cap = bool(tok) and tok[0].isupper() and tok not in _STOP_CAPS
            is_acr = len(tok) >= 2 and tok.isupper() and tok.isalpha()
            if (is_cap and not sent_start) or is_acr:
                run.append(tok)
            else:
                if run:
                    cand[" ".join(run)] += 1
                run = []
            if re.search(r"\d", tok):
                cand[tok] += 1
            sent_start = bool(SENT_END.search(w.text))
            if sent_start and run:
                cand[" ".join(run)] += 1
                run = []
        if run:
            cand[" ".join(run)] += 1

        modes = Counter(u["face"]["mode"] for u in units)
        durs = [u["duration"] for u in units]
        return {
            "full_text": " ".join(u["source_text"] for u in units),
            "speaker_rate_sps": round(speaker_rate, 2),
            "register": self.cfg.register,
            "glossary": [{"term": t, "count": c} for t, c in cand.most_common(40)],
            "stats": {
                "n_units": len(units),
                "median_unit_sec": round(statistics.median(durs), 2) if durs else 0,
                "face_modes": dict(modes),
                "total_speech_sec": round(sum(u["net_speech"] for u in units), 2),
            },
        }

    def _llm_enrich(self, full_text: str, glossary: list[dict]) -> dict:
        terms = ", ".join(g["term"] for g in glossary[:30]) or "(없음)"
        prompt = (
            "다음은 TED 강연 영어 전사입니다. 한국어 더빙 번역을 위한 전역 컨텍스트를 만드세요.\n"
            "JSON 하나만 출력: {\"summary\": 3문장 이내 한국어 요약, "
            "\"tone\": 화자 말투 설명(한국어 한 줄), "
            "\"glossary_ko\": {영어 용어: 한국어 번역(고유명사는 음차/관용 표기)}}\n"
            f"용어 후보: {terms}\n\n전사:\n{full_text[:12000]}"
        )
        raw = self.llm(prompt)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            data = {}
        return {k: data[k] for k in ("summary", "tone", "glossary_ko") if k in data}


# ---------------------------------------------------------------- MT 연결부
_REGISTER_KO = {
    "formal_polite": "강연체 존댓말(~합니다/~입니다 위주, 자연스러우면 ~요 혼용)",
    "casual_polite": "부드러운 해요체",
    "casual": "반말",
}


def build_mt_prompt(unit: dict, global_ctx: dict) -> str:
    """Dubbing-aware MT 단계용 프롬프트. 유닛 1개 → 번역 1회."""
    t = unit["timing"]["target_syllables"]
    gl = global_ctx.get("glossary_ko") or {}
    gl_txt = "\n".join(f"- {k} → {v}" for k, v in list(gl.items())[:30]) or "(없음)"
    chunk_rule = ""
    if len(unit["chunks"]) > 1:
        chunk_lines = "\n".join(
            f"  {n + 1}. \"{c['text']}\" → 약 {c['ko_syllables_ideal']}음절"
            for n, c in enumerate(unit["chunks"]))
        chunk_rule = ("\n원문에 화자가 쉬는 지점이 있습니다. 번역문도 같은 순서로 ' / ' 로 나눠 "
                      f"{len(unit['chunks'])}개 구절로 만드세요:\n{chunk_lines}\n")
    lip = {"full": "입이 정면으로 보이는 구간 → 길이를 엄격히 맞추세요.",
           "partial": "입이 일부 보이는 구간 → 길이를 가능한 맞추세요.",
           "off": "입이 안 보이는 구간 → 길이는 느슨해도 되지만 범위는 지키세요."}.get(
        unit["face"]["mode"], "길이 범위를 지키세요.")
    return (
        "당신은 영상 더빙 번역가입니다. 자막이 아니라 '말할' 문장을 만듭니다.\n"
        f"말투: {_REGISTER_KO.get(global_ctx.get('register'), global_ctx.get('register'))}\n"
        + (f"강연 요약: {global_ctx['summary']}\n" if global_ctx.get("summary") else "")
        + (f"화자 말투: {global_ctx['tone']}\n" if global_ctx.get("tone") else "")
        + f"용어집:\n{gl_txt}\n\n"
        f"이전 문맥: {' '.join(unit['context']['prev']) or '(시작)'}\n"
        f"다음 문맥: {' '.join(unit['context']['next']) or '(끝)'}\n\n"
        f"번역할 원문 ({unit['duration']:.2f}초): \"{unit['source_text']}\"\n"
        + ("" if unit["sentence_complete"] else "※ 문장이 다음 유닛으로 이어집니다. 어순을 무리하게 끝맺지 마세요.\n")
        + f"\n길이 예산: 한국어 {t['min']}~{t['max']}음절 (목표 {t['ideal']}음절). {lip}\n"
        + chunk_rule
        + "의미 손실이 없는 선에서 수식어를 줄이거나 풀어 써서 길이를 맞추세요.\n"
          "출력: 번역문 한 줄만."
    )


def save(ctx: dict, path) -> None:
    Path(path).write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
