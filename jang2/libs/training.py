"""Stage 1 SFT 비복원 5000개 샘플러, 5개 제한 LRU/체크포인트 캐시, T4 배치 증강 및 중단 지점 즉시 재개 모듈."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict
import gc
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from libs.codec import MiniMimiCodec
from libs.config import EDarchConfig
from libs.env import atomic_torch_save, setup_device
from libs.model import EDarchModel, adapt_EDarch_for_korean_vocab
from libs.optim import (
    AMPContext,
    apply_bf16_master_weights_if_supported,
    build_optimizer,
    build_warmup_cosine_scheduler,
    load_optimizer_state_safely,
    resolve_amp_context,
    resolve_optim_type,
    sanitize_optimizer_state_for_save,
    step_optimizer_with_clip,
)
from libs.streaming import EDarchStreamingGenerator
from libs.tokenizer import load_korean_tokenizer

MAX_CACHE_LIMIT = 5


class BoundedPtCache:
    """메모리 점유 폭증을 방지하기 위해 최대 5개까지만 `.pt` 샘플을 유지하는 LRU 캐시입니다."""

    def __init__(self, max_items: int = MAX_CACHE_LIMIT):
        """최대 캐시 개수(상한 5개)와 내부 OrderedDict 저장소를 초기화합니다."""
        self.max_items = max(1, min(MAX_CACHE_LIMIT, int(max_items)))
        self._store: OrderedDict[str, tuple[dict[str, Any], torch.Tensor, int]] = OrderedDict()

    def get(self, key: str) -> Optional[tuple[dict[str, Any], torch.Tensor, int]]:
        """캐시에 키가 존재하면 최근 사용으로 갱신하고 복제된 텐서 튜플을 반환합니다."""
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        item, codes, sim_bin = self._store[key]
        return item, codes.clone(), sim_bin

    def put(self, key: str, value: tuple[dict[str, Any], torch.Tensor, int]) -> None:
        """새 샘플을 캐시에 등록하고 최대 개수(5개) 초과 시 가장 오래된 항목을 즉시 제거합니다."""
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value[0], value[1].clone(), value[2])
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def clear(self) -> None:
        """캐시 내부의 모든 항목을 비웁니다."""
        self._store.clear()


_GLOBAL_PT_CACHE = BoundedPtCache(max_items=MAX_CACHE_LIMIT)


def enforce_checkpoint_cache_limit(
    cp_dir: Path,
    glob_pattern: str = "EDarch_*_epoch_*.pt",
    max_keep: int = MAX_CACHE_LIMIT,
) -> None:
    """체크포인트 디렉터리 내 에폭별 캐시 파일을 최신순 최대 5개까지만 유지하고 오래된 파일을 삭제합니다."""
    if not cp_dir.exists():
        return
    keep_n = max(1, min(MAX_CACHE_LIMIT, int(max_keep)))
    matched = sorted(
        (p for p in cp_dir.glob(glob_pattern) if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    while len(matched) > keep_n:
        oldest = matched.pop(0)
        try:
            oldest.unlink()
            print(f"  [Cache Limit] 최대 {keep_n}개 캐시 제한에 따라 오래된 체크포인트 삭제: {oldest.name}")
        except OSError:
            pass


def read_existing_checkpoint_loss(ckpt_path: Path) -> float:
    """디스크에 이미 저장된 체크포인트가 있으면 그 파일의 최소 손실(`best_val_loss` 또는 `loss`)을 읽어옵니다."""
    if not ckpt_path.exists() or not ckpt_path.is_file():
        return float("inf")
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        candidates: List[float] = []
        b_loss = payload.get("best_val_loss")
        if isinstance(b_loss, (int, float)) and math.isfinite(float(b_loss)) and float(b_loss) > 0.0:
            candidates.append(float(b_loss))
        metrics = payload.get("last_metrics")
        if isinstance(metrics, dict):
            for k in ("val_loss", "epoch_avg_loss", "loss"):
                v = metrics.get(k)
                if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0:
                    candidates.append(float(v))
        return min(candidates) if candidates else float("inf")
    except Exception:
        return float("inf")


def select_non_overlapping_epoch_files(
    all_files: Sequence[Path],
    sample_size: int,
    used_file_names: set[str],
    epoch: int,
    seed: int,
) -> Tuple[List[Path], set[str], int, int]:
    """미사용 파일을 우선 비복원 추출하고, 마지막에 부족한 개수만 기존 사용 풀에서 랜덤 샘플링합니다."""
    total = len(all_files)
    if total == 0:
        return [], used_file_names, 0, 0

    target_n = min(total, sample_size) if sample_size > 0 else total
    rng = random.Random(seed + epoch * 104729)

    unused_pool = [p for p in all_files if p.name not in used_file_names]
    used_pool = [p for p in all_files if p.name in used_file_names]

    if len(unused_pool) == 0:
        used_file_names.clear()
        unused_pool = list(all_files)
        used_pool = []

    if len(unused_pool) >= target_n:
        chosen = rng.sample(unused_pool, target_n)
        for p in chosen:
            used_file_names.add(p.name)
        fresh_cnt = target_n
        overlap_cnt = 0
    else:
        fresh_part = list(unused_pool)
        rng.shuffle(fresh_part)
        fresh_cnt = len(fresh_part)
        needed_overlap = target_n - fresh_cnt
        if len(used_pool) >= needed_overlap:
            overlap_part = rng.sample(used_pool, needed_overlap)
        else:
            overlap_part = list(used_pool)
        overlap_cnt = len(overlap_part)
        chosen = fresh_part + overlap_part
        rng.shuffle(chosen)
        used_file_names.clear()
        for p in overlap_part:
            used_file_names.add(p.name)

    return chosen, used_file_names, fresh_cnt, overlap_cnt


def apply_batch_augmentation(
    codes: torch.Tensor,
    cfg: EDarchConfig,
    training: bool = True,
    acoustic_mask_prob: float = 0.04,
) -> torch.Tensor:
    """T4 소규모 마이크로 배치의 일반화 성능을 높이기 위해 하위 음향 코드북 미세 드롭아웃 증강을 적용합니다."""
    if not training or acoustic_mask_prob <= 0.0:
        return codes
    q = cfg.dep_q
    if q <= 3:
        return codes
    aug = codes.clone()
    fine_tgt = aug[:, 3 : 1 + q, :]
    valid_mask = fine_tgt >= 0
    drop_mask = (torch.rand_like(fine_tgt, dtype=torch.float32) < acoustic_mask_prob) & valid_mask
    if bool(drop_mask.any().item()):
        rand_tokens = torch.randint_like(fine_tgt, low=0, high=cfg.audio_card)
        aug[:, 3 : 1 + q, :] = torch.where(drop_mask, rand_tokens, fine_tgt)
    return aug


def resolve_t4_compatible_batch_plan(
    device: torch.device,
    requested_batch_size: int,
    requested_grad_accum: int,
    requested_crop_frames: Optional[int],
    default_context_frames: int,
) -> Tuple[int, int, int, bool]:
    """Colab T4(15GB) 등 저용량 VRAM GPU를 감지하여 배치 크기와 그래디언트 누적 스텝을 자동 최적화합니다."""
    base_crop = requested_crop_frames if requested_crop_frames is not None else default_context_frames
    if device.type != "cuda":
        return max(1, requested_batch_size), max(1, requested_grad_accum), base_crop, False

    try:
        props = torch.cuda.get_device_properties(device)
        vram_gb = float(props.total_memory) / (1024.0**3)
    except Exception:
        vram_gb = 24.0

    target_effective_batch = max(1, requested_batch_size * requested_grad_accum)
    if vram_gb <= 18.0:
        safe_micro_batch = min(max(1, requested_batch_size), 2)
        safe_accum = max(requested_grad_accum, math.ceil(target_effective_batch / safe_micro_batch))
        safe_crop = min(base_crop, 450)
        return safe_micro_batch, safe_accum, safe_crop, True
    if vram_gb <= 26.0:
        safe_micro_batch = min(max(1, requested_batch_size), 4)
        safe_accum = max(requested_grad_accum, math.ceil(target_effective_batch / safe_micro_batch))
        safe_crop = min(base_crop, 550)
        return safe_micro_batch, safe_accum, safe_crop, True
    return max(1, requested_batch_size), max(1, requested_grad_accum), base_crop, False


def forward_backward_with_oom_split(
    model: EDarchModel, codes: torch.Tensor, sim_bins: torch.Tensor, accum_denom: float,
    amp: AMPContext, cfg_dropout: float, pad_text_weight: float, enable_batch_aug: bool = True,
) -> dict[str, float]:
    """배치 순전파·역전파 중 CUDA OOM 발생 시 마이크로 배치를 1개 단위로 자동 분할 누적하여 중단 없이 처리합니다."""
    device = codes.device
    aug_codes = apply_batch_augmentation(codes, model.cfg, training=enable_batch_aug)
    try:
        with torch.amp.autocast(device_type=device.type, dtype=amp.dtype, enabled=amp.enabled):
            loss, metrics = model.compute_loss(
                aug_codes, speaker_sim_bins=sim_bins, cfg_dropout_prob=cfg_dropout, pad_text_weight=pad_text_weight
            )
            scaled_loss = loss / float(accum_denom)
        (amp.scaler.scale(scaled_loss) if amp.scaler.is_enabled() else scaled_loss).backward()
        return metrics
    except torch.cuda.OutOfMemoryError:
        if codes.shape[0] <= 1:
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        bsz = int(codes.shape[0])
        agg: dict[str, float] = {"loss": 0.0, "text_loss": 0.0, "audio_loss": 0.0, "word_acc": 0.0, "speak_rate": 0.0}
        for i in range(bsz):
            with torch.amp.autocast(device_type=device.type, dtype=amp.dtype, enabled=amp.enabled):
                sub_loss, sub_m = model.compute_loss(
                    aug_codes[i : i + 1], speaker_sim_bins=sim_bins[i : i + 1],
                    cfg_dropout_prob=cfg_dropout, pad_text_weight=pad_text_weight,
                )
                sub_scaled = sub_loss / float(accum_denom * bsz)
            (amp.scaler.scale(sub_scaled) if amp.scaler.is_enabled() else sub_scaled).backward()
            for k in agg:
                agg[k] += float(sub_m.get(k, 0.0)) / float(bsz)
        return agg


def list_preprocessed_pt_files(data_dir: Path) -> list[Path]:
    """지정된 디렉터리 하위에서 정렬된 `.pt` 학습 파일 목록을 수집해 반환합니다."""
    files = sorted(data_dir.rglob("*.pt"))
    if not files:
        raise FileNotFoundError(f"{data_dir}에서 .pt 학습 파일을 찾지 못했습니다.")
    return files


def load_and_validate_pt_item(
    path: Path, expected_total_streams: int, default_sim_bin: int,
    num_speaker_sim_bins: int = 5, text_card: Optional[int] = None,
    audio_card: Optional[int] = None, validate_ranges: bool = True, use_cache: bool = True,
) -> tuple[dict[str, Any], torch.Tensor, int]:
    """최대 5개 LRU 캐시를 활용해 단일 `.pt` 파일을 로드하고 스트림 차원 및 토큰 범위를 검증합니다."""
    cache_key = str(path)
    if use_cache:
        cached = _GLOBAL_PT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    item = torch.load(path, map_location="cpu", weights_only=True)
    codes = item["codes"].long()
    sim_bin = int(item.get("sim_bin", default_sim_bin))
    if codes.ndim != 2 or codes.shape[0] != expected_total_streams:
        raise ValueError(
            f"데이터 스트림 수 불일치 ({path.name}): 기대 [K={expected_total_streams}, T], 실제 {tuple(codes.shape)}."
        )
    if validate_ranges:
        if text_card is not None:
            t_min, t_max = int(codes[0].min().item()), int(codes[0].max().item())
            if t_min < -1 or t_max >= text_card:
                raise ValueError(f"텍스트 토큰 범위 초과 ({path.name}): [{t_min}, {t_max}], 허용 [-1, {text_card - 1}].")
        if audio_card is not None:
            a_min, a_max = int(codes[1:].min().item()), int(codes[1:].max().item())
            if a_min < -1 or a_max >= audio_card:
                raise ValueError(f"오디오 코드북 범위 초과 ({path.name}): [{a_min}, {a_max}], 허용 [-1, {audio_card - 1}].")
        if sim_bin < 0 or sim_bin >= num_speaker_sim_bins:
            raise ValueError(f"화자 유사도 sim_bin 범위 초과 ({path.name}): {sim_bin}.")
    if use_cache:
        _GLOBAL_PT_CACHE.put(cache_key, (item, codes, sim_bin))
    return item, codes, sim_bin


def discover_spm_tokenizer_path(
    explicit_path: Optional[Path],
    search_dirs: Sequence[Optional[Path]],
) -> Optional[Path]:
    """명시된 토크나이저 경로 또는 데이터셋 상위 디렉터리에서 `ko_spm.model` 파일을 자동 탐색합니다."""
    if explicit_path is not None and explicit_path.exists():
        return explicit_path
    candidates: List[Path] = []
    for d in search_dirs:
        if d is None:
            continue
        candidates.append(d / "ko_spm.model")
        if d.parent != d:
            candidates.append(d.parent / "ko_spm.model")
            if d.parent.parent != d.parent:
                candidates.append(d.parent.parent / "ko_spm.model")
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def build_korean_decode_fn(
    sp_model_path: Optional[Path],
    cfg: EDarchConfig,
) -> Optional[Callable[[Sequence[int]], str]]:
    """SentencePiece 모델을 로드하여 특수 토큰을 제외한 한국어 문자열 디코딩 함수를 반환합니다."""
    if sp_model_path is None or not sp_model_path.exists():
        return None
    try:
        sp_proc = load_korean_tokenizer(sp_model_path)
        piece_size = int(sp_proc.GetPieceSize())

        def _decode(token_ids: Sequence[int]) -> str:
            valid = [
                int(t)
                for t in token_ids
                if int(t) not in (cfg.text_pad_id, cfg.text_eos_id)
                and 0 <= int(t) < min(piece_size, cfg.text_card)
            ]
            return sp_proc.DecodeIds(valid) if valid else ""

        return _decode
    except Exception as exc:
        print(f"[Tokenizer] WARNING: 토크나이저 로드 실패 ({sp_model_path}): {exc}")
        return None


class PreprocessedPtDataset(Dataset):
    """전처리된 `.pt` 멀티스트림 코드북 샘플들을 최대 5개 캐시와 함께 로드하고 크롭하는 데이터셋입니다."""

    def __init__(
        self,
        data_dir: Optional[Path],
        crop_frames: int,
        expected_total_streams: int,
        text_card: int,
        audio_card: int,
        default_sim_bin: int,
        text_eos_id: int = 2,
        num_speaker_sim_bins: int = 5,
        file_list: Optional[Sequence[Path]] = None,
        random_crop_jitter: bool = False,
    ):
        """파일 목록을 초기화하고 첫 번째 샘플의 스트림 및 토큰 정합성을 검증합니다."""
        if crop_frames < 1:
            raise ValueError(f"crop_frames({crop_frames})는 1 이상이어야 합니다.")
        if file_list is not None:
            self.files = list(file_list)
        elif data_dir is not None:
            self.files = list_preprocessed_pt_files(data_dir)
        else:
            raise ValueError("data_dir 또는 file_list 중 하나는 반드시 제공되어야 합니다.")

        self.crop_frames = crop_frames
        self.expected_total_streams = expected_total_streams
        self.text_card = text_card
        self.audio_card = audio_card
        self.default_sim_bin = default_sim_bin
        self.text_eos_id = text_eos_id
        self.num_speaker_sim_bins = num_speaker_sim_bins
        self.random_crop_jitter = random_crop_jitter
        self._validated_indices: set[int] = set()

        if self.files:
            _ = self._load_and_validate(0)

    def __len__(self) -> int:
        """전체 학습 샘플 개수를 반환합니다."""
        return len(self.files)

    def _load_and_validate(self, idx: int) -> tuple[torch.Tensor, int]:
        """지정된 인덱스의 `.pt` 샘플을 로드하고 최초 접근 시 범위 정합성을 검증합니다."""
        need_val = idx not in self._validated_indices
        _, codes, sim_bin = load_and_validate_pt_item(
            path=self.files[idx],
            expected_total_streams=self.expected_total_streams,
            default_sim_bin=self.default_sim_bin,
            num_speaker_sim_bins=self.num_speaker_sim_bins,
            text_card=self.text_card,
            audio_card=self.audio_card,
            validate_ranges=need_val,
            use_cache=True,
        )
        if need_val:
            self._validated_indices.add(idx)
        return codes, sim_bin

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """인덱스에 해당하는 멀티스트림 시퀀스와 화자 유사도 구간을 반환합니다."""
        codes, sim_bin = self._load_and_validate(idx)
        total_t = int(codes.shape[1])
        if total_t > self.crop_frames:
            if self.random_crop_jitter:
                max_offset = min(16, total_t - self.crop_frames)
                start_f = random.randint(0, max(0, max_offset))
                codes = codes[:, start_f : start_f + self.crop_frames]
            else:
                codes = codes[:, : self.crop_frames]
        return codes, sim_bin


class CollatePad:
    """가변 길이 멀티스트림 샘플들을 배치 내 최대 프레임 길이로 패딩하는 Collate 호출 객체입니다."""

    def __init__(self, pad_value: int = -1):
        """패딩에 사용할 토큰 값(`zero_token_id`)을 초기화합니다."""
        self.pad_value = pad_value

    def __call__(
        self, batch: list[tuple[torch.Tensor, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """샘플 리스트를 `[B, K, max_T]` 텐서와 `[B]` 화자 유사도 텐서로 묶어 반환합니다."""
        max_t = max(c.shape[1] for c, _ in batch)
        k = batch[0][0].shape[0]
        padded = torch.full((len(batch), k, max_t), self.pad_value, dtype=torch.long)
        sim_bins = torch.empty(len(batch), dtype=torch.long)
        for i, (c, sb) in enumerate(batch):
            padded[i, :, : c.shape[1]] = c
            sim_bins[i] = sb
        return padded, sim_bins


@torch.no_grad()
def run_live_translation_preview(
    model: EDarchModel,
    sample_paths: Sequence[Path],
    cfg: EDarchConfig,
    device: torch.device,
    amp: AMPContext,
    decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    max_samples: int = 2,
    max_src_frames: int = 350,
    tag: str = "Preview",
) -> None:
    """에폭 종료 시 실제 `.pt` 샘플의 소스 영어 음성을 스트리밍 추론해 한국어 번역 결과를 콘솔에 출력합니다."""
    if not sample_paths or max_samples <= 0:
        return
    was_training = model.training
    model.eval()
    chosen = list(sample_paths[:max_samples])
    q = cfg.dep_q
    try:
        print(f"  ┌─ [{tag}] 실시간 스트리밍 한국어 번역 프리뷰 ({len(chosen)}개 샘플) ─────────────────")
        for idx, pt_path in enumerate(chosen, start=1):
            try:
                item, codes, sim_bin = load_and_validate_pt_item(
                    pt_path,
                    expected_total_streams=cfg.total_streams,
                    default_sim_bin=cfg.num_speaker_sim_bins - 1,
                    num_speaker_sim_bins=cfg.num_speaker_sim_bins,
                    validate_ranges=False,
                    use_cache=True,
                )
            except Exception as exc:
                print(f"  │ [{idx}] {pt_path.name} 로드 실패: {exc}")
                continue

            raw_groups = item.get("ref_token_groups")
            if isinstance(raw_groups, list) and raw_groups:
                ref_tokens = [
                    int(t) for grp in raw_groups for t in grp
                    if 0 <= int(t) < cfg.text_card and int(t) not in (cfg.text_pad_id, cfg.text_eos_id)
                ]
            else:
                ref_tokens = [
                    int(t) for t in codes[0].tolist()
                    if 0 <= int(t) < cfg.text_card and int(t) not in (cfg.text_pad_id, cfg.text_eos_id)
                ]

            en_codes = codes[1 + q : 1 + 2 * q]
            raw_ends = item.get("src_end_frames")
            if isinstance(raw_ends, list) and raw_ends:
                src_len = min(int(en_codes.shape[1]), max_src_frames, max(1, int(raw_ends[-1])))
            else:
                src_len = min(int(en_codes.shape[1]), max_src_frames)

            src_seq = en_codes[:, :src_len].unsqueeze(0).to(device)
            sil_code = en_codes[:, -1:].unsqueeze(0).to(device)
            tail_frames = min(75, max(25, int(4.0 * cfg.frame_rate)))

            streamer = EDarchStreamingGenerator(
                model, batch_size=1, cfg_coef=1.0, temp_audio=0.7, temp_text=0.5,
                top_k_audio=200, top_k_text=40, sim_bin=sim_bin,
            )
            emitted: List[int] = []
            eos_hit = False
            with torch.amp.autocast(device_type=device.type, dtype=amp.dtype, enabled=amp.enabled):
                for t in range(src_len):
                    step_out = streamer.step(src_seq[:, :, t : t + 1], suppress_eos=True)
                    if step_out is not None:
                        emitted.append(int(step_out[0][0, 0].item()))
                for _ in range(tail_frames):
                    step_out = streamer.step(sil_code, suppress_eos=False)
                    if step_out is not None:
                        tok_id = int(step_out[0][0, 0].item())
                        emitted.append(tok_id)
                        if tok_id == cfg.text_eos_id:
                            eos_hit = True
                            break

            pred_words = [
                t for t in emitted if t not in (cfg.text_pad_id, cfg.text_eos_id) and 0 <= t < cfg.text_card
            ]
            if decode_fn is not None:
                ref_str = decode_fn(ref_tokens)[:160] or "(빈 정답)"
                pred_str = decode_fn(pred_words)[:160] or "(무음 - 비-PAD 토큰 없음)"
            else:
                ref_str = f"토큰 ID {ref_tokens[:20]}"
                pred_str = f"토큰 ID {pred_words[:20]}" if pred_words else "(무음 - 비-PAD 토큰 없음)"

            print(
                f"  │ [{idx}] {pt_path.name} (src={src_len}f, sim_bin={sim_bin}) | "
                f"비-PAD 토큰: {len(pred_words)}/{len(emitted)} | EOS={eos_hit}"
            )
            print(f"  │   - 정답(KO): {ref_str}")
            print(f"  │   - 예측(KO): {pred_str}")
        print("  └──────────────────────────────────────────────────────────────────────────────")
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _evaluate_sft_validation(
    model: EDarchModel,
    val_loader: DataLoader,
    device: torch.device,
    amp: AMPContext,
    pad_text_weight: float = 0.10,
) -> dict[str, float]:
    """검증 데이터셋에 대해 평균 SFT 손실 및 비-PAD 단어 예측 정확도·발화율을 평가합니다."""
    was_training = model.training
    model.eval()
    total_sum, text_sum, audio_sum, word_acc_sum, speak_rate_sum, count = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    try:
        for codes, sim_bins in val_loader:
            codes = codes.to(device, non_blocking=True)
            sim_bins = sim_bins.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp.dtype, enabled=amp.enabled
            ):
                _, metrics = model.compute_loss(
                    codes,
                    speaker_sim_bins=sim_bins,
                    cfg_dropout_prob=0.0,
                    pad_text_weight=pad_text_weight,
                )
            total_sum += metrics["loss"]
            text_sum += metrics["text_loss"]
            audio_sum += metrics["audio_loss"]
            word_acc_sum += metrics.get("word_acc", 0.0)
            speak_rate_sum += metrics.get("speak_rate", 0.0)
            count += 1
    finally:
        if was_training:
            model.train()

    denom = float(max(1, count))
    return {
        "val_loss": total_sum / denom,
        "val_text_loss": text_sum / denom,
        "val_audio_loss": audio_sum / denom,
        "val_word_acc": word_acc_sum / denom,
        "val_speak_rate": speak_rate_sum / denom,
    }


def run_sft_training(args: argparse.Namespace) -> None:
    """5000개 비복원 샘플링, 코사인 동적 LR, T4 배치 증강 및 중단 지점 즉시 재개가 통합된 Stage 1 학습 루프입니다."""
    if args.grad_accum_steps < 1:
        raise ValueError(f"--grad-accum-steps({args.grad_accum_steps})는 1 이상이어야 합니다.")

    device = setup_device(cpu_only=args.cpu, seed=args.seed, tag="Train")
    pad_text_weight = float(getattr(args, "pad_text_weight", 0.10))
    preview_samples = int(getattr(args, "preview_samples", 2))
    sample_size = int(getattr(args, "sample_size", 5000))

    best_save_path = args.save_path.with_name(f"{args.save_path.stem}_best{args.save_path.suffix}")
    resume_state_path = args.save_path.with_name(f"{args.save_path.stem}_resume{args.save_path.suffix}")
    epoch_cp_dir = args.save_path.parent / "epochs"
    epoch_cp_dir.mkdir(parents=True, exist_ok=True)

    existing_best_loss = min(
        read_existing_checkpoint_loss(args.save_path),
        read_existing_checkpoint_loss(best_save_path),
    )

    start_epoch = 1
    global_step = 0
    best_val_loss = existing_best_loss
    seen_sim_bins: set[int] = set()
    used_file_names: set[str] = set()
    resumed_epoch_file_names: List[str] = []
    completed_batches_in_epoch = 0
    resumed_epoch_loss_sum = 0.0
    saved_codec_state = None
    resume_opt_state = None
    resume_optim_type = None
    resume_sched_state = None
    resume_scaler_state = None

    auto_resume_target: Optional[Path] = args.resume
    if auto_resume_target is None:
        if resume_state_path.exists():
            auto_resume_target = resume_state_path
        elif args.save_path.exists():
            auto_resume_target = args.save_path

    use_bf16_weights = bool(getattr(args, "bf16_weights", False))

    if auto_resume_target is not None and auto_resume_target.exists():
        print(f"[Train] 기존 진행 상태에서 학습 자동 재개 로드(CPU): {auto_resume_target}")
        resume_ckpt = torch.load(auto_resume_target, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(resume_ckpt["config"])
        if args.no_source_audio_loss:
            cfg.train_on_source_audio = False
        model = EDarchModel(cfg)
        if not cfg.train_on_source_audio:
            model.load_state_dict_for_inference(resume_ckpt["model_state_dict"])
        else:
            model.load_state_dict(resume_ckpt["model_state_dict"])

        in_progress_ep = resume_ckpt.get("in_progress_epoch")
        if in_progress_ep is not None and int(resume_ckpt.get("completed_batches_in_epoch", 0)) > 0:
            start_epoch = int(in_progress_ep)
            completed_batches_in_epoch = int(resume_ckpt.get("completed_batches_in_epoch", 0))
            resumed_epoch_loss_sum = float(resume_ckpt.get("resumed_epoch_loss_sum", 0.0))
            resumed_epoch_file_names = list(resume_ckpt.get("current_epoch_file_names", []))
        else:
            start_epoch = int(resume_ckpt.get("epoch", 0)) + 1

        global_step = int(resume_ckpt.get("global_step", 0))
        ckpt_best = float(resume_ckpt.get("best_val_loss", float("inf")))
        best_val_loss = min(best_val_loss, ckpt_best)
        for sb_val in resume_ckpt.get("seen_sim_bins", []):
            seen_sim_bins.add(int(sb_val))
        for fn in resume_ckpt.get("used_file_names", []):
            used_file_names.add(str(fn))
        saved_codec_state = resume_ckpt.get("codec_state_dict")
        resume_opt_state = resume_ckpt.get("optimizer_state_dict")
        resume_optim_type = resume_ckpt.get("optim_type")
        resume_sched_state = resume_ckpt.get("scheduler_state_dict")
        resume_scaler_state = resume_ckpt.get("scaler_state_dict")
        del resume_ckpt
    elif args.init_from is not None:
        if not args.init_from.exists():
            raise FileNotFoundError(f"--init-from 체크포인트를 찾을 수 없습니다: {args.init_from}")
        print(f"[Train] 사전학습 체크포인트 로드(CPU): {args.init_from}")
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        cfg = EDarchConfig.from_dict(init_ckpt["config"])
        if args.no_source_audio_loss:
            cfg.train_on_source_audio = False
        model = EDarchModel(cfg)
        if not cfg.train_on_source_audio:
            model.load_state_dict_for_inference(init_ckpt["model_state_dict"])
        else:
            model.load_state_dict(init_ckpt["model_state_dict"])
        del init_ckpt
        if args.ko_vocab_size is not None and args.ko_vocab_size != cfg.text_card:
            model = adapt_EDarch_for_korean_vocab(model, new_ko_vocab_size=args.ko_vocab_size)
    else:
        cfg = EDarchConfig.from_preset(args.preset)
        if args.no_source_audio_loss:
            cfg.train_on_source_audio = False
        if args.ko_vocab_size is not None:
            cfg.text_card = args.ko_vocab_size
        model = EDarchModel(cfg)

    eff_batch_size, eff_grad_accum, crop_frames, is_low_vram_gpu = resolve_t4_compatible_batch_plan(
        device=device,
        requested_batch_size=args.batch_size,
        requested_grad_accum=args.grad_accum_steps,
        requested_crop_frames=args.crop_frames,
        default_context_frames=cfg.context_frames,
    )
    if is_low_vram_gpu:
        use_bf16_weights = True
        args.grad_checkpointing = True
        print(
            f"[T4/Low-VRAM 최적화] micro_batch={eff_batch_size}, grad_accum={eff_grad_accum} "
            f"(유효 배치={eff_batch_size * eff_grad_accum}), crop_frames={crop_frames}, "
            f"GradCheckpointing=ON, 최대 캐시={MAX_CACHE_LIMIT}개"
        )

    model = apply_bf16_master_weights_if_supported(
        model, device=device, enabled=use_bf16_weights, tag="Train"
    )
    if args.grad_checkpointing:
        model.set_gradient_checkpointing(True)
        print("[Train] Gradient Checkpointing 활성화됨")

    use_demo_codec = args.data_dir is None
    codec = MiniMimiCodec(cfg).to(device) if use_demo_codec else None
    if codec is not None and saved_codec_state is not None:
        codec.load_state_dict(saved_codec_state)
    saved_codec_state = None
    codec_type = "mini_demo" if use_demo_codec else "external_mimi"

    all_train_files: List[Path] = []
    file_by_name: dict[str, Path] = {}
    val_dataloader: Optional[DataLoader] = None
    preview_pt_files: List[Path] = []

    if args.data_dir is not None:
        all_train_files = list_preprocessed_pt_files(args.data_dir)
        file_by_name = {p.name: p for p in all_train_files}
        eff_epoch_files = min(len(all_train_files), sample_size) if sample_size > 0 else len(all_train_files)
        batches_per_epoch = max(1, math.ceil(eff_epoch_files / eff_batch_size))
        preview_pt_files = list(all_train_files[: max(1, preview_samples)])
        print(
            f"[Train] 전체 학습 풀: {len(all_train_files):,}개 | "
            f"에폭당 비복원 샘플링: {eff_epoch_files:,}개 (이미 사용된 파일 기록: {len(used_file_names):,}개)"
        )

        val_dir = getattr(args, "val_data_dir", None)
        if val_dir is not None and val_dir.exists() and any(val_dir.rglob("*.pt")):
            val_files = list_preprocessed_pt_files(val_dir)[:500]
            val_dataset = PreprocessedPtDataset(
                data_dir=None, file_list=val_files, crop_frames=crop_frames,
                expected_total_streams=cfg.total_streams, text_card=cfg.text_card,
                audio_card=cfg.audio_card, default_sim_bin=cfg.num_speaker_sim_bins - 1,
                text_eos_id=cfg.text_eos_id, num_speaker_sim_bins=cfg.num_speaker_sim_bins,
            )
            val_dataloader = DataLoader(
                val_dataset, batch_size=eff_batch_size, shuffle=False,
                num_workers=max(0, min(2, args.num_workers)), pin_memory=(device.type == "cuda"),
                collate_fn=CollatePad(pad_value=cfg.zero_token_id),
            )
            preview_pt_files = list(val_files[: max(1, preview_samples)])
            print(f"[Train] 검증(val) 데이터셋 로드 완료: {len(val_dataset)}개 샘플 ({val_dir})")
    else:
        batches_per_epoch = args.steps_per_epoch

    sp_model_path = discover_spm_tokenizer_path(
        getattr(args, "sp_model", None), [args.data_dir, getattr(args, "val_data_dir", None)]
    )
    decode_fn = build_korean_decode_fn(sp_model_path, cfg)

    updates_per_epoch = max(1, math.ceil(batches_per_epoch / eff_grad_accum))
    total_updates = updates_per_epoch * max(1, args.epochs)
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else max(1, int(total_updates * 0.05))

    optim_type = resolve_optim_type(
        optim_arg=getattr(args, "optim", "adamw"),
        use_8bit_adam=bool(getattr(args, "use_8bit_adam", False)) or is_low_vram_gpu,
        device=device, tag="Train",
    )
    optimizer = build_optimizer(
        model=model, lr=args.lr, weight_decay=args.weight_decay, optim_type=optim_type, tag="Train"
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_updates=total_updates, warmup_steps=warmup_steps,
        min_total_ratio=float(getattr(args, "lr_min_ratio", 0.02)), mode="min",
        patience=int(getattr(args, "lr_patience", 2500)),
        epoch_patience=int(getattr(args, "lr_epoch_patience", 1)),
        factor=float(getattr(args, "lr_factor", 0.5)),
        threshold=float(getattr(args, "lr_threshold", 1e-3)),
        cooldown=int(getattr(args, "lr_cooldown", 500)),
    )
    amp = resolve_amp_context(device=device, no_amp=args.no_amp)

    if resume_opt_state is not None:
        load_optimizer_state_safely(
            optimizer=optimizer, state_dict=resume_opt_state,
            saved_optim_type=resume_optim_type, current_optim_type=optim_type, tag="Train",
        )
        del resume_opt_state
    if resume_sched_state is not None:
        scheduler.load_state_dict(resume_sched_state)
        del resume_sched_state
    if resume_scaler_state is not None and amp.scaler.is_enabled():
        amp.scaler.load_state_dict(resume_scaler_state)
    del resume_scaler_state

    if start_epoch > args.epochs:
        print(f"[Train] 이미 epoch {start_epoch - 1}/{args.epochs}까지 완료되어 있습니다.")
        return

    def _build_payload(
        ep_done: int, in_prog_ep: Optional[int], done_batches: int,
        ep_loss_acc: float, cur_ep_names: Sequence[str], metrics_val: dict[str, float],
    ) -> dict[str, Any]:
        default_sb = max(seen_sim_bins) if seen_sim_bins else (cfg.num_speaker_sim_bins - 1)
        payload: dict[str, Any] = {
            "config": asdict(cfg), "stage": "sft_stage1", "codec_type": codec_type,
            "optim_type": optim_type, "default_sim_bin": int(default_sb),
            "seen_sim_bins": sorted(seen_sim_bins), "best_val_loss": best_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": sanitize_optimizer_state_for_save(optimizer.state_dict()),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": amp.scaler.state_dict() if amp.scaler.is_enabled() else None,
            "epoch": ep_done, "in_progress_epoch": in_prog_ep,
            "completed_batches_in_epoch": done_batches, "resumed_epoch_loss_sum": ep_loss_acc,
            "current_epoch_file_names": list(cur_ep_names), "used_file_names": sorted(used_file_names),
            "global_step": global_step, "last_metrics": dict(metrics_val),
        }
        if codec is not None:
            payload["codec_state_dict"] = codec.state_dict()
        return payload

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        _GLOBAL_PT_CACHE.clear()

        if all_train_files:
            if epoch == start_epoch and completed_batches_in_epoch > 0 and resumed_epoch_file_names:
                epoch_files = [file_by_name[n] for n in resumed_epoch_file_names if n in file_by_name]
                print(
                    f"[Resume] Epoch {epoch} 중단 지점 복원: 전체 {len(epoch_files):,}개 파일 중 "
                    f"이미 완료된 {completed_batches_in_epoch}개 배치를 건너뛰고 즉시 재개합니다."
                )
            else:
                completed_batches_in_epoch = 0
                resumed_epoch_loss_sum = 0.0
                epoch_files, used_file_names, fresh_c, overlap_c = select_non_overlapping_epoch_files(
                    all_files=all_train_files, sample_size=sample_size,
                    used_file_names=used_file_names, epoch=epoch, seed=args.seed,
                )
                print(
                    f"[Epoch {epoch}/{args.epochs} 샘플링] 총 {len(epoch_files):,}개 파일 배정 "
                    f"(신규 미사용={fresh_c:,}개, 마지막 구간 랜덤 재샘플링={overlap_c:,}개, "
                    f"누적 사용 기록={len(used_file_names):,}/{len(all_train_files):,}개)"
                )

            cur_ep_names = [p.name for p in epoch_files]
            skip_items = min(len(epoch_files), completed_batches_in_epoch * eff_batch_size)
            remaining_files = epoch_files[skip_items:]
            total_num_batches = max(1, math.ceil(len(epoch_files) / eff_batch_size))

            epoch_ds = PreprocessedPtDataset(
                data_dir=None, file_list=remaining_files, crop_frames=crop_frames,
                expected_total_streams=cfg.total_streams, text_card=cfg.text_card,
                audio_card=cfg.audio_card, default_sim_bin=cfg.num_speaker_sim_bins - 1,
                text_eos_id=cfg.text_eos_id, num_speaker_sim_bins=cfg.num_speaker_sim_bins,
                random_crop_jitter=True,
            )
            batch_iter: Any = DataLoader(
                epoch_ds, batch_size=eff_batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                collate_fn=CollatePad(pad_value=cfg.zero_token_id),
            )
        else:
            assert codec is not None
            cur_ep_names = []
            completed_batches_in_epoch = 0
            resumed_epoch_loss_sum = 0.0
            total_num_batches = args.steps_per_epoch

            def _synthetic_batches():
                num_samples = args.num_frames * codec.hop_length
                for _ in range(args.steps_per_epoch):
                    with torch.no_grad():
                        src_wav = torch.randn(eff_batch_size, 1, num_samples, device=device)
                        tgt_wav = torch.randn(eff_batch_size, 1, num_samples, device=device)
                        src_codes = codec.encode(src_wav)
                        tgt_codes = codec.encode(tgt_wav)
                    tgt_text = torch.randint(4, cfg.text_card, (eff_batch_size, 1, args.num_frames), device=device)
                    tgt_text[:, :, : min(3, args.num_frames)] = cfg.text_pad_id
                    if args.num_frames > 4:
                        tgt_text[:, :, -1] = cfg.text_eos_id
                    codes = torch.cat([tgt_text, tgt_codes, src_codes], dim=1)
                    sim_bins = torch.randint(0, cfg.num_speaker_sim_bins, (eff_batch_size,), device=device)
                    yield codes, sim_bins

            batch_iter = _synthetic_batches()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        full_accum_batches = (total_num_batches // eff_grad_accum) * eff_grad_accum
        epoch_loss = resumed_epoch_loss_sum
        num_steps = completed_batches_in_epoch
        accum_loss_sum = 0.0
        accum_loss_count = 0
        last_metrics: dict[str, float] = {}

        for rel_step, (codes, sim_bins) in enumerate(batch_iter, start=1):
            step = completed_batches_in_epoch + rel_step
            seen_sim_bins.update(int(x) for x in sim_bins.detach().cpu().tolist())
            codes = codes.to(device, non_blocking=True)
            sim_bins = sim_bins.to(device, non_blocking=True)

            is_last_batch = step >= total_num_batches
            accum_denom = (
                max(1, total_num_batches - full_accum_batches)
                if step > full_accum_batches
                else eff_grad_accum
            )

            metrics = forward_backward_with_oom_split(
                model=model, codes=codes, sim_bins=sim_bins, accum_denom=float(accum_denom),
                amp=amp, cfg_dropout=args.cfg_dropout, pad_text_weight=pad_text_weight,
                enable_batch_aug=(not use_demo_codec),
            )
            accum_loss_sum += metrics["loss"]
            accum_loss_count += 1
            epoch_loss += metrics["loss"]
            num_steps = step
            last_metrics = dict(metrics)

            if step % eff_grad_accum == 0 or is_last_batch:
                step_avg_loss = accum_loss_sum / max(1, accum_loss_count)
                accum_loss_sum, accum_loss_count = 0.0, 0
                if step_optimizer_with_clip(
                    model=model, optimizer=optimizer, scheduler=scheduler,
                    scaler=amp.scaler, grad_clip=args.grad_clip, step_metric=step_avg_loss,
                ):
                    global_step += 1
                    save_every = int(getattr(args, "save_every", 0))
                    if save_every > 0 and global_step % save_every == 0 and not is_last_batch:
                        mid_payload = _build_payload(
                            max(0, epoch - 1), epoch, step, epoch_loss, cur_ep_names, last_metrics
                        )
                        atomic_torch_save(mid_payload, resume_state_path)
                        print(f"  [Resume Save] 중간 진행 위치 저장 완료 (epoch={epoch}, batch={step}/{total_num_batches}, opt={global_step})")

            if rel_step == 1 or step % 10 == 0 or is_last_batch:
                cur_lr = optimizer.param_groups[0]["lr"]
                w_acc = metrics.get("word_acc", 0.0) * 100.0
                s_rate = metrics.get("speak_rate", 0.0) * 100.0
                print(
                    f"  [Epoch {epoch}/{args.epochs} | Batch {step}/{total_num_batches} (opt={global_step})] "
                    f"loss={metrics['loss']:.4f} (text={metrics['text_loss']:.4f}, audio={metrics['audio_loss']:.4f}) "
                    f"word_acc={w_acc:.1f}% speak={s_rate:.1f}% lr={cur_lr:.2e}"
                )

        completed_batches_in_epoch, resumed_epoch_loss_sum = 0, 0.0
        avg_loss = epoch_loss / max(1, num_steps)
        last_metrics["epoch_avg_loss"] = avg_loss
        val_msg, epoch_monitor_loss = "", avg_loss
        if val_dataloader is not None:
            val_metrics = _evaluate_sft_validation(model, val_dataloader, device, amp, pad_text_weight=pad_text_weight)
            last_metrics.update(val_metrics)
            val_loss = val_metrics["val_loss"]
            epoch_monitor_loss = val_loss
            val_msg = (
                f" | val_loss={val_loss:.4f} (text={val_metrics['val_text_loss']:.4f}, "
                f"audio={val_metrics['val_audio_loss']:.4f}, word_acc={val_metrics['val_word_acc'] * 100.0:.1f}%, "
                f"speak={val_metrics['val_speak_rate'] * 100.0:.1f}%)"
            )

        scheduler.observe_epoch_metric(epoch_monitor_loss)
        elapsed_m = (time.perf_counter() - ep_t0) / 60.0
        print(f"[Epoch {epoch}/{args.epochs} 완료 ({elapsed_m:.1f}분)] avg_loss={avg_loss:.4f}{val_msg}")

        if preview_pt_files and preview_samples > 0:
            run_live_translation_preview(
                model=model, sample_paths=preview_pt_files, cfg=cfg, device=device,
                amp=amp, decode_fn=decode_fn, max_samples=preview_samples, tag=f"SFT Epoch {epoch}",
            )

        improved_loss = epoch_monitor_loss < best_val_loss
        if improved_loss:
            best_val_loss = epoch_monitor_loss

        ep_payload = _build_payload(epoch, None, 0, 0.0, [], last_metrics)
        atomic_torch_save(ep_payload, resume_state_path)
        ep_cp_file = epoch_cp_dir / f"EDarch_sft_epoch_{epoch:03d}.pt"
        atomic_torch_save(ep_payload, ep_cp_file)
        enforce_checkpoint_cache_limit(epoch_cp_dir, "EDarch_sft_epoch_*.pt", max_keep=MAX_CACHE_LIMIT)
        print(f"  -> [Epoch Checkpoint] 에폭 {epoch} 체크포인트 저장됨 (캐시 최대 {MAX_CACHE_LIMIT}개 유지): {ep_cp_file}")

        disk_loss_now = min(read_existing_checkpoint_loss(args.save_path), read_existing_checkpoint_loss(best_save_path))
        if improved_loss and epoch_monitor_loss <= disk_loss_now:
            atomic_torch_save(ep_payload, args.save_path)
            atomic_torch_save(ep_payload, best_save_path)
            print(f"  -> [Best 갱신] 현재 손실({epoch_monitor_loss:.4f})이 기존 최소 손실보다 작아 저장본을 갱신했습니다: {args.save_path}")
        else:
            print(f"  -> [기존 저장본 유지] 기존 저장본 손실({disk_loss_now:.4f})이 현재 에폭 손실({epoch_monitor_loss:.4f})보다 작아 기존 가중치를 유지합니다.")

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Done] Stage 1 SFT 학습 완료 (최종 최적 가중치: {args.save_path}, 최소 손실={best_val_loss:.4f})")
