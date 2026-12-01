"""EDarch 통합 아키텍처(Whisper + Qwen2.5 + Depformer) 및 사전학습 이식 자체 검증 스크립트."""

from __future__ import annotations

from pathlib import Path

from libs.cli import build_verify_parser
from libs.env import ensure_venv_and_reexec


def main() -> None:
    """가상환경을 준비한 뒤 통합 신경망 무결성 및 선택적 사전학습 HF 백본 이식을 검증합니다."""
    parser = build_verify_parser()
    args = parser.parse_args()

    ensure_venv_and_reexec(
        script_path=Path(__file__),
        venv_dir=args.venv_dir,
        torch_index_url=args.torch_index_url,
        cpu_only=args.cpu,
        reinstall=args.reinstall,
        no_venv=args.no_venv,
    )

    from libs.streaming import run_bottom_up_verification

    run_bottom_up_verification(
        num_codebooks=args.num_codebooks,
        verify_pretrained=args.verify_pretrained,
        llm_backbone=args.llm_backbone,
        src_audio_encoder=args.src_audio_encoder,
        init_mimi_codebooks=args.init_mimi_codebooks,
    )


if __name__ == "__main__":
    main()
