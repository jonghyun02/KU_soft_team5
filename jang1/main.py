"""
AI 자동 더빙 파이프라인 CLI 엔트리포인트 (4GB VRAM 로컬 추론 모드).

사용 예시:
    python main.py --input workspace/input/lecture.mp4 --output workspace/output/dubbed_ko.mp4 --source-lang en --target-lang ko
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.pipeline import AutoDubbingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4GB VRAM 로컬 추론 & Colab T4 파인튜닝 기반 AI 자동 더빙 파이프라인"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="원본 입력 영상 파일 경로 (예: workspace/input/lecture.mp4)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="workspace/output/output_dubbed.mp4",
        help="최종 더빙 영상 출력 경로",
    )
    parser.add_argument(
        "--source-lang", "-s",
        type=str,
        default="en",
        help="원본 음성 언어 코드 (예: en, ko, ja, zh)",
    )
    parser.add_argument(
        "--target-lang", "-t",
        type=str,
        default="ko",
        help="목표 더빙 언어 코드 (예: ko, en, ja, zh)",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/inference_4gb_vram.yaml",
        help="하드웨어 및 파이프라인 설정 YAML 파일 경로",
    )
    parser.add_argument(
        "--work-dir", "-w",
        type=str,
        default="workspace",
        help="중간 산출물 및 dubbing_manifest.json 체크포인트 저장 폴더",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="기존 체크포인트를 무시하고 처음(Stage 0)부터 새로 실행",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()

    pipeline = AutoDubbingPipeline(
        config_path=args.config,
        work_dir=args.work_dir,
    )
    pipeline.run(
        input_video=args.input,
        output_video=args.output,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
