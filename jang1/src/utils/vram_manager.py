from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from typing import Any, Generator

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None


class VRAMGuard:

    """4GB VRAM 환경에서 단일 모델 점유 원칙을 보장하기 위해 GPU 메모리를 감시하고 강제 회수하는 유틸리티 클래스입니다."""
    _baseline_hw_used_mb: float | None = None

    @classmethod
    def _ensure_baseline(cls) -> float:
        """초기 CUDA 드라이버 컨텍스트가 점유하는 기본 하드웨어 메모리를 측정하여 기준점으로 저장합니다."""
        if cls._baseline_hw_used_mb is None:
            if torch is not None and torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                cls._baseline_hw_used_mb = (total_b - free_b) / (1024 ** 2)
            else:
                cls._baseline_hw_used_mb = 0.0
        return cls._baseline_hw_used_mb

    @staticmethod
    def get_vram_usage_mb() -> dict[str, float]:
        """PyTorch 현재/피크 할당량과 외부 C++ CUDA 엔진을 포함한 실제 하드웨어 활성 VRAM 사용량(MB)을 반환합니다."""
        if torch is None or not torch.cuda.is_available():
            return {
                "allocated_mb": 0.0,
                "peak_allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "hw_active_mb": 0.0,
                "free_mb": 0.0,
                "total_mb": 0.0,
            }

        baseline = VRAMGuard._ensure_baseline()
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        free_mem, total_mem = torch.cuda.mem_get_info()
        hw_used = (total_mem - free_mem) / (1024 ** 2)
        hw_active = max(allocated, hw_used - baseline)
        return {
            "allocated_mb": round(allocated, 1),
            "peak_allocated_mb": round(peak_alloc, 1),
            "reserved_mb": round(reserved, 1),
            "hw_active_mb": round(max(0.0, hw_active), 1),
            "free_mb": round(free_mem / (1024 ** 2), 1),
            "total_mb": round(total_mem / (1024 ** 2), 1),
        }

    @staticmethod
    def log_vram(tag: str = "") -> None:
        """지정된 태그와 함께 현재 GPU 메모리 점유 상태를 로그에 기록합니다."""
        stats = VRAMGuard.get_vram_usage_mb()
        logger.info(
            f"[VRAMGuard | {tag}] Active: {stats['hw_active_mb']} MB "
            f"(Torch Alloc: {stats['allocated_mb']} MB | Peak: {stats['peak_allocated_mb']} MB | "
            f"Free: {stats.get('free_mb', 0.0)} MB)"
        )

    @staticmethod
    def clear_vram(tag: str = "cleanup") -> None:
        """파이썬 가비지 컬렉션과 PyTorch CUDA 캐시 초기화를 강제 수행합니다."""
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        VRAMGuard.log_vram(f"After {tag}")

    @staticmethod
    def unload_model(*models: Any, tag: str = "model_unload") -> None:
        """모델 객체의 close/unload 메서드를 호출하고 CPU로 이동시킨 뒤 GPU 캐시를 비웁니다."""
        for model in models:
            if model is not None:
                try:
                    if hasattr(model, "close") and callable(model.close):
                        model.close()
                except Exception:
                    pass
                try:
                    if hasattr(model, "unload") and callable(model.unload):
                        model.unload()
                except Exception:
                    pass
                try:
                    if hasattr(model, "to") and callable(model.to):
                        model.to("cpu")
                except Exception:
                    pass
        del models
        VRAMGuard.clear_vram(tag=tag)

    @staticmethod
    @contextmanager
    def stage_context(stage_name: str, max_budget_mb: float = 3400.0) -> Generator[None, None, None]:
        """Stage 실행 전후로 VRAM을 초기화하고 피크 메모리 예산 초과 여부를 감시하는 컨텍스트 매니저입니다."""
        VRAMGuard.clear_vram(tag=f"Pre-{stage_name}")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            VRAMGuard._ensure_baseline()
        try:
            yield
        finally:
            stats = VRAMGuard.get_vram_usage_mb()
            observed_peak = max(stats["peak_allocated_mb"], stats["hw_active_mb"])
            if observed_peak > max_budget_mb:
                logger.warning(
                    f"[VRAM Warning] {stage_name} exceeded budget: "
                    f"Peak {observed_peak} MB > {max_budget_mb} MB"
                )
            VRAMGuard.clear_vram(tag=f"Post-{stage_name}")
