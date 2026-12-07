from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration.store import CalibrationStore


@dataclass(frozen=True)
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray  # monde -> caméra
    t: np.ndarray
    size: tuple[int, int]


@dataclass(frozen=True)
class Pose3D:
    points: np.ndarray  # (J, 3) mètres, repère monde Z haut ; NaN si non triangulé
    reproj_px: np.ndarray  # (J,) erreur de reprojection moyenne
    views: np.ndarray  # (J,) nombre de caméras retenues


class Rig:
    def __init__(self, cameras: dict[str, CameraModel], min_score: float = 0.3, max_reproj_px: float = 8.0) -> None:
        if len(cameras) < 2:
            raise ValueError("Au moins 2 caméras sont nécessaires.")
        self.cameras = cameras
        self.min_score = min_score
        self.max_reproj_px = max_reproj_px

    @classmethod
    def from_store(cls, store: CalibrationStore, cam_ids: list[str], **kw) -> "Rig":
        cams = {}
        for cid in cam_ids:
            i, p = store.load_intrinsics(cid), store.load_pose(cid)
            cams[cid] = CameraModel(i.K, i.dist, p.R, p.t, i.size)
        return cls(cams, **kw)

    def project(self, cam_id: str, pts3d: np.ndarray) -> np.ndarray:
        c = self.cameras[cam_id]
        rvec, _ = cv2.Rodrigues(c.R)
        out, _ = cv2.projectPoints(np.asarray(pts3d, np.float64).reshape(-1, 1, 3), rvec, c.t, c.K, c.dist)
        return out.reshape(-1, 2)

    def _fit(self, used: list[str], norm: dict, joints2d: dict, k: int):
        """DLT pondérée sur les caméras `used`. Renvoie (X, erreurs px par caméra) ou None
        si la solution est dégénérée ou située derrière une caméra."""
        rows = []
        for cid in used:
            c = self.cameras[cid]
            x, y = norm[cid][k]
            w = joints2d[cid][k, 2]
            P = np.hstack([c.R, c.t.reshape(3, 1)])
            rows.append(w * (x * P[2] - P[0]))
            rows.append(w * (y * P[2] - P[1]))
        X = np.linalg.svd(np.array(rows))[2][-1]
        if abs(X[3]) < 1e-12:
            return None
        X = X[:3] / X[3]
        if any((self.cameras[cid].R @ X + self.cameras[cid].t)[2] <= 0 for cid in used):
            return None
        return X, {cid: float(np.linalg.norm(self.project(cid, X)[0] - joints2d[cid][k, :2])) for cid in used}

    def triangulate(self, joints2d: dict[str, np.ndarray]) -> Pose3D:
        """joints2d : {id_caméra: (J, 3) x, y, score en pixels}. Triangulation DLT pondérée par le score.
        Si l'erreur de reprojection dépasse le seuil, on retire la caméra dont l'absence donne le meilleur
        accord (leave-one-out), tant qu'il reste au moins 2 vues ; sinon l'articulation reste NaN."""
        n = next(iter(joints2d.values())).shape[0]
        norm = {
            cid: cv2.undistortPoints(j[:, :2].reshape(-1, 1, 2).astype(np.float64),
                                     self.cameras[cid].K, self.cameras[cid].dist).reshape(-1, 2)
            for cid, j in joints2d.items()
        }
        pts = np.full((n, 3), np.nan)
        err = np.full(n, np.nan)
        views = np.zeros(n, int)
        for k in range(n):
            used = [cid for cid, j in joints2d.items() if j[k, 2] >= self.min_score and np.all(np.isfinite(j[k, :2]))]
            while len(used) >= 2:
                fit = self._fit(used, norm, joints2d, k)
                if fit and max(fit[1].values()) <= self.max_reproj_px:
                    pts[k], err[k], views[k] = fit[0], float(np.mean(list(fit[1].values()))), len(used)
                    break
                if len(used) == 2:
                    break
                best, best_score = None, np.inf
                for c in used:
                    sub = [u for u in used if u != c]
                    f = self._fit(sub, norm, joints2d, k)
                    score = max(f[1].values()) if f else np.inf
                    if score < best_score:
                        best, best_score = sub, score
                if best is None:
                    break
                used = best
        return Pose3D(pts, err, views)
