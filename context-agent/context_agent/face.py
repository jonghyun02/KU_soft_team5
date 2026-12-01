"""입술 판정(InsightFace 결과) → 프레임별 face.mode → 타임라인/유닛별 통계.

지원 입력 형식
1) 프레임 단위 InsightFace 출력
   {"fps": 25, "width": 1920, "height": 1080,
    "frames": [{"t": 0.0, "faces": [{"bbox": [x1,y1,x2,y2], "det_score": 0.93,
                                      "kps": [[x,y]x5], "pose": [pitch, yaw, roll]}]}]}
   - kps 순서: 왼눈, 오른눈, 코, 왼입꼬리, 오른입꼬리 (InsightFace 5-point)
   - pose 없으면 kps로 yaw 근사
2) 이미 판정된 구간
   {"intervals": [{"start": 0.0, "end": 3.2, "mode": "full"}, ...]}
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .schema import AgentConfig, FaceStats

MODES = ("full", "partial", "off")


@dataclass
class FaceTrack:
    t: np.ndarray        # 프레임 시각
    mode: np.ndarray     # 'full' | 'partial' | 'off'
    fps: float

    def stats(self, t0: float, t1: float, cfg: AgentConfig) -> FaceStats:
        sel = (self.t >= t0) & (self.t < t1)
        m = self.mode[sel]
        n = int(m.size)
        if n == 0:
            return FaceStats("unknown", 0.0, 0.0, 0.0, 0)
        r = {k: float((m == k).mean()) for k in MODES}
        if r["full"] >= cfg.full_ratio:
            mode = "full"
        elif r["full"] + r["partial"] >= cfg.partial_ratio:
            mode = "partial"
        else:
            mode = "off"
        return FaceStats(mode, round(r["full"], 3), round(r["partial"], 3), round(r["off"], 3), n)

    def intervals(self) -> list[dict]:
        out = []
        if self.t.size == 0:
            return out
        dt = 1.0 / self.fps
        s, cur = 0, self.mode[0]
        for k in range(1, len(self.mode) + 1):
            if k == len(self.mode) or self.mode[k] != cur:
                out.append({"start": round(float(self.t[s]), 3),
                            "end": round(float(self.t[k - 1] + dt), 3),
                            "mode": str(cur)})
                if k < len(self.mode):
                    s, cur = k, self.mode[k]
        return out


def _yaw_from_kps(kps) -> float:
    """5점 랜드마크로 yaw 근사(도). 코가 두 눈 중앙에서 얼마나 치우쳤는지."""
    le, re, nose = np.asarray(kps[0]), np.asarray(kps[1]), np.asarray(kps[2])
    iod = np.linalg.norm(re - le)
    if iod < 1e-6:
        return 90.0
    offset = (nose[0] - (le[0] + re[0]) / 2) / iod  # 정면 ≈ 0, 옆얼굴 ≈ ±0.5 이상
    return float(np.degrees(np.arcsin(np.clip(offset * 2, -1, 1))))


def classify_face(face: Optional[dict], frame_h: float, cfg: AgentConfig) -> str:
    if not face or face.get("det_score", 1.0) < cfg.min_det_score:
        return "off"
    x1, y1, x2, y2 = face["bbox"]
    if frame_h and (y2 - y1) / frame_h < cfg.min_face_height:
        return "off"  # 너무 작으면 립싱크 의미 없음
    if face.get("pose") is not None:
        pitch, yaw = float(face["pose"][0]), float(face["pose"][1])
    elif face.get("kps") is not None:
        pitch, yaw = 0.0, _yaw_from_kps(face["kps"])
    else:
        pitch, yaw = 0.0, 0.0
    kps = face.get("kps")
    if kps is not None and len(kps) >= 5:
        # 입꼬리 두 점이 bbox 안에 있어야 입이 보인다고 판단
        for mx, my in kps[3:5]:
            if not (x1 <= mx <= x2 and y1 <= my <= y2):
                return "off"
    if abs(yaw) > cfg.max_visible_yaw:
        return "off"
    if abs(yaw) <= cfg.frontal_yaw and abs(pitch) <= cfg.frontal_yaw:
        return "full"
    return "partial"


def _smooth(modes: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return modes
    half = win // 2
    out = modes.copy()
    for k in range(len(modes)):
        c = Counter(modes[max(0, k - half):k + half + 1])
        out[k] = c.most_common(1)[0][0]
    return out


def load_face(src: Union[str, Path, dict, None], cfg: AgentConfig) -> Optional[FaceTrack]:
    if src is None:
        return None
    data = src if isinstance(src, dict) else json.loads(Path(src).read_text(encoding="utf-8"))

    if "intervals" in data:
        fps = float(data.get("fps", 25))
        ivs = sorted(data["intervals"], key=lambda d: d["start"])
        if not ivs:
            return None
        t = np.arange(0.0, ivs[-1]["end"], 1.0 / fps)
        mode = np.full(t.shape, "off", dtype=object)
        for iv in ivs:
            m = iv["mode"].replace("patial", "partial")  # 오타 허용
            mode[(t >= iv["start"]) & (t < iv["end"])] = m
        return FaceTrack(t, mode, fps)

    fps = float(data.get("fps", 25))
    frame_h = float(data.get("height", 0))
    ts, ms = [], []
    for fr in data.get("frames", []):
        faces = fr.get("faces") or []
        # 단일 화자 가정: 가장 큰 얼굴 = 화자
        main = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]),
                   default=None)
        ts.append(float(fr["t"]))
        ms.append(classify_face(main, frame_h, cfg))
    if not ts:
        return None
    order = np.argsort(ts)
    t = np.asarray(ts)[order]
    mode = np.asarray(ms, dtype=object)[order]
    mode = _smooth(mode, int(round(cfg.face_smooth_sec * fps)) | 1)
    return FaceTrack(t, mode, fps)
