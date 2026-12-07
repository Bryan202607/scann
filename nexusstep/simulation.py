"""Données simulées pour le mode test/simulation isolée (rôle Développeur), les tests et les aperçus."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration.geometry import board_points
from .config import BoardConfig
from .fusion3d import CameraModel, Rig
from .skeleton import INDEX, JOINTS

SIZE = (1280, 720)


def default_intrinsics() -> tuple[np.ndarray, np.ndarray]:
    return (np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]]),
            np.array([-0.10, 0.02, 0.0, 0.0, 0.0]))


def look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pose (R, t) monde -> caméra d'une caméra placée en `center` visant `target`, monde Z haut."""
    f = target - center
    f = f / np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    return R, -R @ center


def make_rig(side_m: float = 6.0, height_m: float = 2.2) -> Rig:
    K, dist = default_intrinsics()
    cams = {}
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        R, t = look_at(np.array([sx * side_m / 2, sy * side_m / 2, height_m]), np.array([0, 0, 1.0]))
        cams[f"cam{i}"] = CameraModel(K, dist, R, t, SIZE)
    return Rig(cams)


@dataclass(frozen=True)
class Body:
    thigh: float = 0.45
    shank: float = 0.43
    hip_half: float = 0.10
    torso: float = 0.50
    shoulder_half: float = 0.19
    upper_arm: float = 0.30
    forearm: float = 0.27


def walking_pose(body: Body, t: float, speed: float = 1.2, cadence_hz: float = 0.9, x0: float = -1.5,
                 phase: float = 0.0) -> np.ndarray:
    """Brindille (17, 3) en marche le long de +x, à l'instant t (s). Longueurs d'os constantes."""
    w = 2 * np.pi * cadence_hz
    legs, arms = {}, {}
    for side, offset, sy in (("l", 0.0, 1.0), ("r", np.pi, -1.0)):
        ph = w * t + phase + offset
        a = 0.40 * np.sin(ph)
        b = a - 0.9 * max(0.0, np.sin(ph + 1.0))
        hip = np.array([0, sy * body.hip_half, 0.0])
        knee = hip + body.thigh * np.array([np.sin(a), 0, -np.cos(a)])
        legs[side] = (hip, knee, knee + body.shank * np.array([np.sin(b), 0, -np.cos(b)]))
        g = -0.35 * np.sin(ph)
        sh = np.array([0, sy * body.shoulder_half, body.torso - 0.03])
        el = sh + body.upper_arm * np.array([np.sin(g), 0, -np.cos(g)])
        arms[side] = (sh, el, el + body.forearm * np.array([np.sin(g + 0.3), 0, -np.cos(g + 0.3)]))
    lift = 0.08 - min(leg[2][2] for leg in legs.values())  # le pied le plus bas est à 8 cm du sol
    origin = np.array([x0 + speed * t, 0.0, lift])
    p = np.zeros((len(JOINTS), 3))
    for side in ("l", "r"):
        p[INDEX[f"{side}_hip"]], p[INDEX[f"{side}_knee"]], p[INDEX[f"{side}_ankle"]] = (origin + v for v in legs[side])
        p[INDEX[f"{side}_shoulder"]], p[INDEX[f"{side}_elbow"]], p[INDEX[f"{side}_wrist"]] = (origin + v for v in arms[side])
    neck = origin + np.array([0, 0, body.torso])
    p[INDEX["nose"]] = neck + [0.10, 0, 0.20]
    for side, sy in (("l", 1.0), ("r", -1.0)):
        p[INDEX[f"{side}_eye"]] = neck + [0.07, sy * 0.03, 0.24]
        p[INDEX[f"{side}_ear"]] = neck + [-0.02, sy * 0.08, 0.14]
    return p


def scale_rig(rig: Rig, factor: float) -> Rig:
    """Rig dont l'échelle métrique est fausse (ex. case de mire mal mesurée) : toutes les longueurs x factor."""
    return Rig({cid: CameraModel(c.K, c.dist, c.R, c.t * factor, c.size) for cid, c in rig.cameras.items()})


def detect_2d(rig: Rig, pts3d: np.ndarray, rng: np.random.Generator, noise_px: float = 1.0) -> dict[str, np.ndarray]:
    """Détections 2D simulées (x, y, score) par caméra, avec bruit gaussien ; score 0 hors image."""
    out = {}
    for cid, cam in rig.cameras.items():
        xy = rig.project(cid, pts3d) + rng.normal(0, noise_px, (len(pts3d), 2))
        inside = (xy[:, 0] > 0) & (xy[:, 0] < cam.size[0]) & (xy[:, 1] > 0) & (xy[:, 1] < cam.size[1])
        out[cid] = np.column_stack([xy, np.where(inside, 0.9, 0.0)])
    return out


def synthetic_board_views(board: BoardConfig, K: np.ndarray, dist: np.ndarray, size: tuple[int, int],
                          n: int, noise_px: float, rng: np.random.Generator) -> list[np.ndarray]:
    """n vues d'une mire avec poses aléatoires, entièrement dans l'image."""
    obj = board_points(board)
    center = np.array([(board.cols - 1) / 2, (board.rows - 1) / 2, 0]) * board.square_m
    views = []
    while len(views) < n:
        rvec = rng.uniform(-0.5, 0.5, 3)
        R, _ = cv2.Rodrigues(rvec)
        tvec = -R @ center + np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2), rng.uniform(1.2, 2.0)])
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        pts = pts.reshape(-1, 2) + rng.normal(0, noise_px, (len(obj), 2))
        if pts[:, 0].min() > 0 and pts[:, 0].max() < size[0] and pts[:, 1].min() > 0 and pts[:, 1].max() < size[1]:
            views.append(pts.astype(np.float32))
    return views


def simulate_walk(rig: Rig, body: Body, rng: np.random.Generator, noise_px: float = 1.0, fps: int = 24,
                  duration: float = 2.4, randomize: bool = True) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Une marche simulée : vérité terrain (F, 17, 3) et détections 2D bruitées par image.
    `randomize` fait varier phase, vitesse et cadence d'une marche à l'autre."""
    kw = {}
    if randomize:
        kw = {"phase": rng.uniform(0, 2 * np.pi), "speed": rng.normal(1.2, 0.05), "cadence_hz": rng.normal(0.9, 0.03)}
    truth = np.stack([walking_pose(body, t, **kw) for t in np.arange(0, duration, 1 / fps)])
    return truth, [detect_2d(rig, p, rng, noise_px) for p in truth]
