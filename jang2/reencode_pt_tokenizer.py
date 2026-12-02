"""기존 전처리 `.pt` 파일의 Mimi 오디오 코드는 유지하고 텍스트 스트림만 새 LLM 토크나이저로 고속 변환하는 진입점 스크립트."""

from __future__ import annotations

from pathlib import Path

from libs.cli import build_reencode_parser
from libs.env import ensure_venv_and_reexec


def main() -> None:
    """CLI 인자를 파싱하고 가상환경을 확인한 뒤 `.pt` 텍스트 스트림 고속 재인코딩을 실행합니다."""
    parser = build_reencode_parser()
    args = parser.parse_args()
    ensure_venv_and_reexec(
        script_path=Path(__file__),
        venv_dir=args.venv_dir,
        torch_index_url=args.torch_index_url,
        cpu_only=args.cpu,
        reinstall=args.reinstall,
        no_venv=args.no_venv,
    )
    from libs.reencode import run_reencode_pt_dataset

    run_reencode_pt_dataset(args)


if __name__ == "__main__":
    main()
