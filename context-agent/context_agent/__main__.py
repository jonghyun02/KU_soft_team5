"""python -m context_agent --transcript whisperx.json --face face.json --vocals vocals.wav -o context.json"""
import argparse
import sys

from . import AgentConfig, ContextAgent, save


def _force_utf8_stdio():
    # Windows 에서 파이프/리다이렉트 시 cp949 로 출력돼 한글이 깨지는 문제 방지
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def main():
    _force_utf8_stdio()
    ap =argparse.ArgumentParser(description="Context Agent: 전사 + 입술판정 + 보컬 → 더빙 컨텍스트")
    ap.add_argument("--transcript", required=True, help="WhisperX align 결과 JSON")
    ap.add_argument("--face", help="InsightFace 프레임 JSON 또는 face.mode 구간 JSON")
    ap.add_argument("--vocals", help="Mel-Band RoFormer 보컬 stem WAV")
    ap.add_argument("-o", "--out", default="context.json")
    ap.add_argument("--min-unit", type=float, default=1.2)
    ap.add_argument("--max-unit", type=float, default=8.0)
    ap.add_argument("--register", default="formal_polite",
                    choices=["formal_polite", "casual_polite", "casual"])
    a = ap.parse_args()

    cfg = AgentConfig(min_unit=a.min_unit, max_unit=a.max_unit, register=a.register)
    ctx = ContextAgent(cfg).run(a.transcript, face=a.face, vocals=a.vocals)
    save(ctx, a.out)
    s = ctx["global"]["stats"]
    print(f"[context-agent] {s['n_units']} units, median {s['median_unit_sec']}s, "
          f"face={s['face_modes']}, speaker {ctx['global']['speaker_rate_sps']} syl/s → {a.out}")


if __name__ == "__main__":
    main()
