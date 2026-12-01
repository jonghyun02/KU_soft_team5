"""기존 전처리 `.pt` 데이터셋의 Mimi 오디오 코드는 그대로 보존하면서 텍스트 스트림만 새 LLM 토크나이저로 고속 재인코딩하는 모듈."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from libs.audio_encoder import extract_whisper_log_mel, inspect_hf_whisper_config
from libs.codec import ExternalMimiCodec, SAMPLE_RATE
from libs.config import EDarchConfig
from libs.env import atomic_torch_save, setup_device
from libs.preprocessing_common import fast_scandir_files
from libs.tokenizer import (
    HFTokenizerAdapter,
    TokenizerProtocol,
    load_korean_tokenizer,
    save_hf_tokenizer_meta,
)


def _place_tokens_monotonically(
    new_ids: Sequence[int],
    new_pieces: Sequence[str],
    span_start: int,
    span_end: int,
    min_frame: int,
    max_frame: int,
) -> List[Tuple[int, int]]:
    """재인코딩된 토큰 시퀀스를 기존 발화 프레임 구간 `[span_start, span_end]` 내에 단조 증가 배치합니다."""
    n_toks = len(new_ids)
    if n_toks == 0 or max_frame < min_frame:
        return []

    eff_start = max(min_frame, min(span_start, max_frame))
    eff_end = max(eff_start, min(span_end, max_frame))
    span_len = eff_end - eff_start + 1

    if n_toks == 1:
        return [(eff_start, int(new_ids[0]))]

    if span_len <= n_toks:
        # 구간이 새 토큰 수보다 좁으면 max_frame까지 최대한 늘려 1프레임씩 순차 배치
        end_limit = min(max_frame, eff_start + n_toks - 1)
        avail = end_limit - eff_start + 1
        if avail < n_toks:
            eff_start = max(min_frame, max_frame - n_toks + 1)
            avail = max_frame - eff_start + 1
        placed: List[Tuple[int, int]] = []
        for idx, tid in enumerate(new_ids[:avail]):
            placed.append((eff_start + idx, int(tid)))
        return placed

    weights: List[float] = []
    for idx in range(n_toks):
        piece = new_pieces[idx] if idx < len(new_pieces) else ""
        cleaned = piece.replace("\u2581", "").strip()
        weights.append(float(max(1, len(cleaned))))

    total_w = sum(weights)
    placed_frames: List[int] = []
    acc_w = 0.0
    for idx, w in enumerate(weights):
        frac = acc_w / max(1e-8, total_w)
        target_f = eff_start + int(round(frac * (span_len - 1)))
        min_allowed = (placed_frames[-1] + 1) if placed_frames else eff_start
        max_allowed = eff_end - (n_toks - 1 - idx)
        chosen_f = max(min_allowed, min(target_f, max_allowed))
        placed_frames.append(chosen_f)
        acc_w += w

    return [(f_pos, int(tid)) for f_pos, tid in zip(placed_frames, new_ids)]


def reencode_pt_payload(
    payload: Dict[str, Any],
    old_tok: TokenizerProtocol,
    new_tok: TokenizerProtocol,
) -> Dict[str, Any]:
    """단일 `.pt` 딕셔너리의 오디오 코드(`codes[1:]`)를 보존하고 텍스트 스트림(`codes[0]`)과 `ref_token_groups`만 새 토크나이저로 변환합니다."""
    codes = payload["codes"]
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or codes.shape[0] < 2:
        raise ValueError(f"유효하지 않은 codes 텐서 형상입니다: {getattr(codes, 'shape', None)}")

    codes_long = codes.long().clone()
    total_frames = int(codes_long.shape[1])
    old_text_row = codes_long[0]

    old_eos = int(old_tok.eos_id())
    old_pad = int(old_tok.pad_id())
    new_eos = int(new_tok.eos_id())
    new_pad = int(new_tok.pad_id())

    eos_positions = torch.nonzero(old_text_row == old_eos, as_tuple=False).reshape(-1)
    eos_frame = int(eos_positions[0].item()) if eos_positions.numel() > 0 else (total_frames - 1)
    eos_frame = max(0, min(eos_frame, total_frames - 1))

    # 기존 스트림 0에서 (프레임 위치, 기존 토큰 ID) 목록 추출
    old_events: List[Tuple[int, int]] = []
    for f_idx in range(eos_frame):
        tid = int(old_text_row[f_idx].item())
        if tid >= 0 and tid != old_pad and tid != old_eos:
            old_events.append((f_idx, tid))

    raw_groups = payload.get("ref_token_groups")
    group_spans: List[Tuple[int, int, List[int]]] = []

    if isinstance(raw_groups, list) and raw_groups and old_events:
        # ref_token_groups와 old_events를 순서대로 매칭해 발화별 [시작 프레임, 종료 프레임] 복원
        ev_cursor = 0
        total_ev = len(old_events)
        for raw_grp in raw_groups:
            grp_ids = [
                int(t) for t in raw_grp if int(t) >= 0 and int(t) not in (old_pad, old_eos)
            ]
            if not grp_ids:
                group_spans.append((-1, -1, []))
                continue
            matched_frames: List[int] = []
            search_cur = ev_cursor
            for g_tid in grp_ids:
                while search_cur < total_ev and old_events[search_cur][1] != g_tid:
                    search_cur += 1
                if search_cur < total_ev:
                    matched_frames.append(old_events[search_cur][0])
                    search_cur += 1
            if matched_frames:
                ev_cursor = search_cur
                group_spans.append((matched_frames[0], matched_frames[-1], grp_ids))
            else:
                # 매칭 누락 시 전체 남은 구간에서 추정
                fallback_f = old_events[min(ev_cursor, total_ev - 1)][0]
                group_spans.append((fallback_f, fallback_f, grp_ids))
    elif old_events:
        all_ids = [tid for _, tid in old_events]
        group_spans.append((old_events[0][0], old_events[-1][0], all_ids))

    new_text_row = torch.full((total_frames,), new_pad, dtype=torch.long)
    new_ref_groups: List[List[int]] = []

    # 각 발화의 새 토큰들을 원래 발화 구간에 맞게 단조 증가 배치
    valid_indices = [i for i, (_, _, g_ids) in enumerate(group_spans) if g_ids]
    decoded_new_groups: List[Tuple[int, int, List[int], List[str]]] = []
    for s_f, e_f, old_grp_ids in group_spans:
        if not old_grp_ids:
            decoded_new_groups.append((s_f, e_f, [], []))
            continue
        ko_text = old_tok.DecodeIds(old_grp_ids)
        new_ids = list(new_tok.EncodeAsIds(ko_text))
        new_pieces = list(new_tok.EncodeAsPieces(ko_text))
        decoded_new_groups.append((s_f, e_f, new_ids, new_pieces))

    min_cursor = 0
    max_word_frame = max(0, eos_frame - 1)
    for idx, (s_f, e_f, new_ids, new_pieces) in enumerate(decoded_new_groups):
        new_ref_groups.append([int(t) for t in new_ids])
        if not new_ids or s_f < 0:
            continue
        # 뒤쪽 남은 발화들이 최소 1프레임씩 확보할 수 있도록 상한 예약
        remaining_toks = sum(
            max(1, len(decoded_new_groups[j][2]))
            for j in valid_indices
            if j > idx and len(decoded_new_groups[j][2]) > 0
        )
        cur_max = max(min_cursor, max_word_frame - remaining_toks)
        # 다음 발화가 시작되기 전 여유 공간이 있으면 약간 확장 허용
        next_start = max_word_frame
        for j in valid_indices:
            if j > idx and decoded_new_groups[j][0] > e_f:
                next_start = decoded_new_groups[j][0] - 1
                break
        span_end = max(e_f, min(next_start, e_f + max(0, len(new_ids) - (e_f - s_f + 1))))
        span_end = min(span_end, cur_max)

        placed = _place_tokens_monotonically(
            new_ids=new_ids,
            new_pieces=new_pieces,
            span_start=s_f,
            span_end=span_end,
            min_frame=min_cursor,
            max_frame=cur_max,
        )
        for f_pos, tid in placed:
            new_text_row[f_pos] = tid
            min_cursor = f_pos + 1

    # 기존에 -1(zero_token_id)로 마스킹된 구간이 있었다면 유지
    neg_mask = old_text_row < 0
    if bool(neg_mask.any().item()):
        new_text_row = torch.where(neg_mask, old_text_row, new_text_row)

    new_text_row[eos_frame] = new_eos
    codes_long[0] = new_text_row

    out_payload = dict(payload)
    out_payload["codes"] = codes_long
    if isinstance(raw_groups, list):
        out_payload["ref_token_groups"] = new_ref_groups
    out_payload["text_eos_id"] = new_eos
    out_payload["text_pad_id"] = new_pad
    if isinstance(new_tok, HFTokenizerAdapter):
        out_payload["tokenizer_model_id"] = new_tok.model_id
    return out_payload


@torch.inference_mode()
def add_whisper_mel_to_pt_payload(
    payload: Dict[str, Any],
    mimi_decode_fn: Callable[[torch.Tensor], torch.Tensor],
    n_mels: int = 80,
) -> Dict[str, Any]:
    """기존 `.pt`의 소스 영어 Mimi 코드(`codes[1+Q : 1+2Q]`)를 복원해 FP16 Whisper `src_mel`을 추가합니다."""
    codes = payload["codes"]
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or codes.shape[0] < 3:
        raise ValueError(f"유효하지 않은 codes 텐서 형상입니다: {getattr(codes, 'shape', None)}")
    k_total, total_frames = int(codes.shape[0]), int(codes.shape[1])
    if (k_total - 1) % 2 != 0:
        raise ValueError(f"멀티스트림 수({k_total})가 1 + 2Q 규격에 맞지 않습니다.")
    q = (k_total - 1) // 2
    en_codes = codes[1 + q : 1 + 2 * q].long().unsqueeze(0)  # [1, Q, T]
    en_wav_24k = mimi_decode_fn(en_codes).reshape(-1).float().cpu()
    src_mel = (
        extract_whisper_log_mel(
            en_wav_24k,
            orig_sr=SAMPLE_RATE,
            n_mels=int(n_mels),
            target_edarch_frames=total_frames,
        )
        .to(dtype=torch.float16)
        .cpu()
    )
    out = dict(payload)
    out["codes"] = codes[: 1 + q].long().contiguous()
    out["src_mel"] = src_mel
    return out


def run_reencode_pt_dataset(args: argparse.Namespace) -> dict[str, int]:
    """디렉터리 내 모든 `.pt` 파일에 대해 텍스트 LLM 토크나이저 재인코딩 및/또는 Whisper `src_mel` 추가를 수행합니다."""
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir is not None else src_dir
    if not src_dir.exists():
        raise FileNotFoundError(f"원본 .pt 디렉터리를 찾을 수 없습니다: {src_dir}")

    do_reencode_text = args.old_tokenizer is not None
    do_add_mel = bool(getattr(args, "add_whisper_mel", False)) or bool(
        getattr(args, "src_audio_encoder", None)
    )
    if not do_reencode_text and not do_add_mel:
        raise ValueError(
            "--old-tokenizer(텍스트 재인코딩) 또는 --add-whisper-mel(Whisper Mel 추가) 중 하나 이상을 지정하세요."
        )

    old_tok: Optional[TokenizerProtocol] = None
    new_tok: Optional[TokenizerProtocol] = None
    if do_reencode_text:
        old_tok = load_korean_tokenizer(args.old_tokenizer)
        new_tok = load_korean_tokenizer(
            args.hf_tokenizer,
            vocab_size=getattr(args, "vocab_size", None),
        )
        print(
            f"[Reencode] 텍스트 토크나이저 변환 활성화\n"
            f"  - 기존: {args.old_tokenizer} (vocab={old_tok.GetPieceSize()}, eos={old_tok.eos_id()}, pad={old_tok.pad_id()})\n"
            f"  - 신규: {args.hf_tokenizer} (vocab={new_tok.GetPieceSize()}, eos={new_tok.eos_id()}, pad={new_tok.pad_id()})"
        )

    _, pt_files = fast_scandir_files([src_dir], ".pt")
    if not pt_files:
        raise FileNotFoundError(f"{src_dir} 하위에서 .pt 파일을 찾지 못했습니다.")

    max_files = getattr(args, "max_files", None)
    if max_files is not None and max_files > 0:
        pt_files = pt_files[:max_files]

    mimi_decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    mel_bins = int(getattr(args, "whisper_num_mels", 0) or 0)
    gpu_lock = threading.Lock()
    if do_add_mel:
        if mel_bins <= 0:
            src_enc = getattr(args, "src_audio_encoder", None)
            if src_enc:
                mel_bins = int(inspect_hf_whisper_config(str(src_enc))["num_mel_bins"])
            else:
                mel_bins = 80
        first_sample = torch.load(pt_files[0], map_location="cpu", weights_only=True)
        q_detected = (int(first_sample["codes"].shape[0]) - 1) // 2
        del first_sample
        dep_sched = (
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8]
            if q_detected == 16
            else list(range(q_detected))
        )
        mimi_cfg = EDarchConfig(
            num_codebooks_per_stream=q_detected,
            depformer_weights_schedule=dep_sched,
        )
        device = setup_device(cpu_only=bool(getattr(args, "cpu", False)), seed=42, tag="Reencode")
        mimi_model_id = str(getattr(args, "mimi_model", "kyutai/mimi") or "kyutai/mimi")
        print(
            f"[Reencode] Whisper Log-Mel 추가 활성화 (n_mels={mel_bins}, "
            f"mimi={mimi_model_id}, Q={q_detected}, device={device})"
        )
        mimi_codec = ExternalMimiCodec(mimi_cfg, model_id=mimi_model_id).to(device).eval()

        @torch.inference_mode()
        def _decode_mimi(en_codes: torch.Tensor) -> torch.Tensor:
            with gpu_lock:
                return mimi_codec.decode(en_codes.to(device)).cpu()

        mimi_decode_fn = _decode_mimi

    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(new_tok, HFTokenizerAdapter):
        meta_path = save_hf_tokenizer_meta(out_dir, new_tok)
        print(f"[Reencode] 새 LLM 토크나이저 메타 저장 완료: {meta_path}")

    overwrite = bool(getattr(args, "overwrite", False))
    in_place = src_dir == out_dir
    num_workers = max(1, int(getattr(args, "num_workers", 8)))

    t0 = time.perf_counter()
    converted = 0
    skipped = 0
    failed = 0

    def _convert_one(src_path_str: str) -> str:
        src_p = Path(src_path_str)
        rel = src_p.relative_to(src_dir)
        dst_p = out_dir / rel
        if not in_place and not overwrite and dst_p.exists():
            return "skipped"
        try:
            payload = torch.load(src_p, map_location="cpu", weights_only=True)
            already_text_ok = (
                not do_reencode_text
                or (
                    isinstance(new_tok, HFTokenizerAdapter)
                    and payload.get("tokenizer_model_id") == new_tok.model_id
                )
            )
            already_mel_ok = (
                not do_add_mel
                or (
                    isinstance(payload.get("src_mel"), torch.Tensor)
                    and int(payload["src_mel"].shape[0]) == mel_bins
                )
            )
            if in_place and not overwrite and already_text_ok and already_mel_ok:
                return "skipped"

            cur_payload = payload
            if do_reencode_text and (overwrite or not already_text_ok or not in_place):
                assert old_tok is not None and new_tok is not None
                cur_payload = reencode_pt_payload(cur_payload, old_tok=old_tok, new_tok=new_tok)
            if do_add_mel and (overwrite or not already_mel_ok or not in_place):
                assert mimi_decode_fn is not None
                cur_payload = add_whisper_mel_to_pt_payload(
                    cur_payload, mimi_decode_fn=mimi_decode_fn, n_mels=mel_bins
                )

            dst_p.parent.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(cur_payload, dst_p)
            return "converted"
        except Exception as exc:
            print(f"[Reencode] ERROR ({src_p.name}): {exc}")
            return "failed"

    total = len(pt_files)
    print(f"[Reencode] 총 {total:,}개 .pt 파일 고속 변환 시작 (workers={num_workers})...")
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for idx, status in enumerate(pool.map(_convert_one, pt_files), start=1):
            if status == "converted":
                converted += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
            if idx % 500 == 0 or idx == total:
                elapsed = time.perf_counter() - t0
                rate = idx / max(1e-3, elapsed)
                print(
                    f"  [Reencode] {idx:,}/{total:,} 완료 "
                    f"(변환={converted:,}, 스킵={skipped:,}, 실패={failed:,}, {rate:.1f} files/s)"
                )

    print(
        f"[Done] .pt 변환 완료 ({time.perf_counter() - t0:.1f}초): "
        f"변환={converted:,}, 스킵={skipped:,}, 실패={failed:,} -> {out_dir}"
    )
    return {"converted": converted, "skipped": skipped, "failed": failed}
