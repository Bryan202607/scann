"""Mesures biométriques des membres inférieurs à partir d'une séquence de brindilles 3D (mètres, Z haut)."""
from __future__ import annotations

import numpy as np

from .skeleton import INDEX

FEATURES = (
    "thigh_l", "thigh_r", "shank_l", "shank_r", "leg_l", "leg_r", "hip_width",
    "foot_dist_min", "foot_dist_max", "step_len_min", "step_len_max",
    "cadence", "knee_flex_max_l", "knee_flex_max_r",
)
KIND = {n: "length" for n in FEATURES}
KIND.update({"cadence": "rate", "knee_flex_max_l": "angle", "knee_flex_max_r": "angle"})
_LEG_JOINTS = [INDEX[f"{s}_{j}"] for s in "lr" for j in ("hip", "knee", "ankle")]


class GaitError(ValueError):
    pass


def _median3(x: np.ndarray) -> np.ndarray:
    return np.median(np.stack([np.r_[x[0], x[:-1]], x, np.r_[x[1:], x[-1]]]), axis=0)


def _refine(series: np.ndarray, i: int) -> float:
    """Valeur de l'extremum local autour de l'indice i : ajustement parabolique sur 5 échantillons
    (évite le biais d'un filtre médian sur un pic et réduit le bruit)."""
    lo, hi = max(0, i - 2), min(len(series), i + 3)
    if hi - lo < 5:
        return float(series[i])
    x = np.arange(lo, hi) - i
    a, b, c = np.polyfit(x, series[lo:hi], 2)
    if abs(a) < 1e-12 or abs(-b / (2 * a)) > 2:
        return float(series[i])
    return float(c - b * b / (4 * a))


def _step_extrema(sep: np.ndarray) -> list[int]:
    """Indices des doubles appuis : extrema alternés de l'écart longitudinal signé entre les chevilles."""
    amp = np.max(np.abs(sep))
    found: list[int] = []
    for i in range(1, len(sep) - 1):
        peak = sep[i] >= sep[i - 1] and sep[i] > sep[i + 1]
        trough = sep[i] <= sep[i - 1] and sep[i] < sep[i + 1]
        if (peak or trough) and abs(sep[i]) >= 0.4 * amp:
            if found and np.sign(sep[found[-1]]) == np.sign(sep[i]):
                if abs(sep[i]) > abs(sep[found[-1]]):
                    found[-1] = i
            else:
                found.append(i)
    return found


def measure(points: np.ndarray, fps: float, min_distance_m: float = 1.0) -> dict[str, float]:
    """points : (F, 17, 3). Longueurs en mètres, cadence en pas/s, angles en degrés.
    Lève GaitError si la marche est inexploitable (trop d'images invalides, trajet trop court, < 2 pas)."""
    valid = np.isfinite(points[:, _LEG_JOINTS, :]).all(axis=(1, 2))
    if valid.sum() < max(10, 0.7 * len(points)):
        raise GaitError(f"Seulement {int(valid.sum())}/{len(points)} images avec les jambes triangulées.")
    P = points[valid]
    T = np.arange(len(points))[valid] / fps

    def dist(a: str, b: str) -> np.ndarray:
        return np.linalg.norm(P[:, INDEX[a]] - P[:, INDEX[b]], axis=1)

    f: dict[str, float] = {}
    for s in "lr":
        thigh, shank = np.median(dist(f"{s}_hip", f"{s}_knee")), np.median(dist(f"{s}_knee", f"{s}_ankle"))
        f[f"thigh_{s}"], f[f"shank_{s}"], f[f"leg_{s}"] = float(thigh), float(shank), float(thigh + shank)
    f["hip_width"] = float(np.median(dist("l_hip", "r_hip")))

    pelvis = (P[:, INDEX["l_hip"]] + P[:, INDEX["r_hip"]]) / 2
    disp = pelvis[-1, :2] - pelvis[0, :2]
    walked = float(np.linalg.norm(disp))
    if walked < min_distance_m:
        raise GaitError(f"Trajet de {walked:.2f} m < {min_distance_m:.2f} m.")
    u = disp / walked
    al, ar = P[:, INDEX["l_ankle"], :], P[:, INDEX["r_ankle"], :]

    gap = np.linalg.norm((al - ar)[:, :2], axis=1)  # écart horizontal entre les pieds
    f["foot_dist_max"] = _refine(gap, int(np.argmax(gap)))
    f["foot_dist_min"] = _refine(gap, int(np.argmin(gap)))

    sep = (al - ar)[:, :2] @ u  # écart longitudinal signé
    steps = _step_extrema(sep)
    if len(steps) < 2:
        raise GaitError(f"{len(steps)} pas détecté(s), 2 minimum.")
    lengths = [abs(_refine(sep, i)) for i in steps]
    f["step_len_min"], f["step_len_max"] = float(min(lengths)), float(max(lengths))
    f["cadence"] = float((len(steps) - 1) / (T[steps[-1]] - T[steps[0]]))

    for s in "lr":
        v1 = P[:, INDEX[f"{s}_hip"]] - P[:, INDEX[f"{s}_knee"]]
        v2 = P[:, INDEX[f"{s}_ankle"]] - P[:, INDEX[f"{s}_knee"]]
        cos = np.einsum("ij,ij->i", v1, v2) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
        flex = 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
        f[f"knee_flex_max_{s}"] = _refine(flex, int(np.argmax(flex)))
    return {n: f[n] for n in FEATURES}
