from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .balance import Balance
from .fusion3d import Rig
from .gait import measure


@dataclass(frozen=True)
class WalkResult:
    points: np.ndarray  # (F, 17, 3)
    raw: dict[str, float]
    corrected: dict[str, float]
    ms_triangulation: float
    ms_measure: float


def walk_features(rig: Rig, detections: list[dict[str, np.ndarray]], fps: float,
                  balance: Balance | None = None) -> WalkResult:
    """Détections 2D de chaque image -> brindille 3D -> mesures des jambes -> mesures corrigées par la balance."""
    t0 = time.perf_counter()
    points = np.stack([rig.triangulate(d).points for d in detections])
    t1 = time.perf_counter()
    raw = measure(points, fps)
    t2 = time.perf_counter()
    return WalkResult(points, raw, balance.apply(raw) if balance else raw, (t1 - t0) * 1000, (t2 - t1) * 1000)
