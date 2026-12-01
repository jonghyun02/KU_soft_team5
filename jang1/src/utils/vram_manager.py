"""
4GB VRAM 환경을 위한 엄격한 GPU 메모리 생명주기 관리자 (VRAMGuard).
각 Stage 또는 Batch Ping-Pong 스왑 시 모델을 CPU로 내리고 가비지 컬렉션 및 CUDA 캐시를 강제 초기화합니다.
PyTorch 텐서 메모리뿐만 아니라 C++ CUDA 백엔드(CTranslate2, llama.cpp cuBLAS)의 실제 하드웨어 VRAM도 추적합니다.
"""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from typing import Any, Generator

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None  # type: ignore


class VRAMGuard:
    """단일 모델만 4GB VRAM을 점유하도록 보장하는 메모리 가드."""

    _baseline_driver_mb: float | None = None

    @classmethod
    def _ensure_baseline(cls) -> float:
        if cls._baseline_driver_mb is None and torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.init()
                free_mem, total_mem = torch.cuda.mem_get_info()
                cls._baseline_driver_mb = max(0.0, (total_mem - free_mem) / (1024 ** 2))
            except Exception:
                cls._baseline_driver_mb = 0.0
        return cls._baseline_driver_mb or 0.0

    @staticmethod
    def get_vram_usage_mb() -> dict[str, float]:
        """현재 할당 및 예약된 GPU VRAM(MB)과 실제 하드웨어 사용량(MB)을 반환합니다."""
        if torch is None or not torch.cuda.is_available():
            return {
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "active_hw_mb": 0.0,
                "hw_used_mb": 0.0,
                "free_mb": 0.0,
                "total_mb": 0.0,
            }

        base_mb = VRAMGuard._ensure_baseline()
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        free_mem, total_mem = torch.cuda.mem_get_info()
        hw_used = (total_mem - free_mem) / (1024 ** 2)
        active_hw = max(allocated, max(0.0, hw_used - base_mb))
        return {
            "allocated_mb": round(allocated, 1),
            "reserved_mb": round(reserved, 1),
            "active_hw_mb": round(active_hw, 1),
            "hw_used_mb": round(hw_used, 1),
            "free_mb": round(free_mem / (1024 ** 2), 1),
            "total_mb": round(total_mem / (1024 ** 2), 1),
        }

    @staticmethod
    def log_vram(tag: str = "") -> None:
        stats = VRAMGuard.get_vram_usage_mb()
        logger.info(
            f"[VRAMGuard | {tag}] Active: {stats['active_hw_mb']} MB "
            f"(PyTorch: {stats['allocated_mb']} MB | Total HW: {stats['hw_used_mb']} / {stats['total_mb']} MB)"
        )

    @staticmethod
    def clear_vram(tag: str = "cleanup") -> None:
        """가비지 컬렉터 및 PyTorch CUDA 캐시를 강제로 비웁니다."""
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        VRAMGuard.log_vram(f"After {tag}")

    @staticmethod
    def unload_model(*models: Any, tag: str = "model_unload") -> None:
        """모델 객체를 CPU로 이동시킨 후 참조를 제거하고 VRAM을 초기화합니다."""
        for model in models:
            if model is not None:
                try:
                    if hasattr(model, "unload") and callable(model.unload):
                        model.unload()
                    elif hasattr(model, "to"):
                        model.to("cpu")
                except Exception:
                    pass
                del model
        VRAMGuard.clear_vram(tag=tag)

    @staticmethod
    @contextmanager
    def stage_context(stage_name: str, max_budget_mb: float = 3400.0) -> Generator[None, None, None]:
        """Stage 시작 전/후로 VRAM을 강제 초기화하고 예산 초과 여부를 감시하는 컨텍스트 매니저."""
        VRAMGuard.clear_vram(tag=f"Pre-{stage_name}")
        try:
            yield
        finally:
            stats = VRAMGuard.get_vram_usage_mb()
            if stats["active_hw_mb"] > max_budget_mb:
                logger.warning(
                    f"[VRAM Warning] {stage_name} exceeded budget: "
                    f"{stats['active_hw_mb']} MB > {max_budget_mb} MB"
                )
            VRAMGuard.clear_vram(tag=f"Post-{stage_name}")
