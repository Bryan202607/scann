from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import BoardConfig

# Repère monde = repère de la mire posée à plat au sol, axe Z vers le haut.
# La convention OpenCV de la mire a Z vers le sol : on la retourne d'un demi-tour autour de X.
_BOARD_TO_WORLD = np.diag([1.0, -1.0, -1.0])


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Intrinsics:
    K: np.ndarray  # 3x3
    dist: np.ndarray  # (5,)
    size: tuple[int, int]  # (largeur, hauteur)
    rms: float  # erreur de reprojection, pixels


@dataclass(frozen=True)
class Pose:
    R: np.ndarray  # monde -> caméra, 3x3
    t: np.ndarray  # (3,), mètres
    reproj_px: float

    @property
    def center(self) -> np.ndarray:
        """Position de la caméra dans le repère monde (mètres)."""
        return -self.R.T @ self.t


def board_points(board: BoardConfig) -> np.ndarray:
    """Coins internes de la mire en mètres, z=0, ordre ligne par ligne (ordre OpenCV)."""
    xs, ys = np.meshgrid(np.arange(board.cols), np.arange(board.rows))
    pts = np.zeros((board.rows * board.cols, 3), np.float32)
    pts[:, 0] = xs.ravel() * board.square_m
    pts[:, 1] = ys.ravel() * board.square_m
    return pts


def find_corners(gray: np.ndarray, board: BoardConfig) -> np.ndarray | None:
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, (board.cols, board.rows), flags)
    return corners.reshape(-1, 2).astype(np.float32) if ok else None


def check_frame_size(frame_shape: tuple[int, ...], intr: Intrinsics, cam_id: str) -> None:
    """La calibration n'est valable qu'à la résolution où elle a été faite."""
    h, w = frame_shape[:2]
    if (w, h) != tuple(intr.size):
        raise CalibrationError(
            f"{cam_id}: image {w}x{h} différente de la calibration {intr.size[0]}x{intr.size[1]} "
            f": refaire 'intrinsics {cam_id}' à la résolution utilisée."
        )


def calibrate_intrinsics(
    views: list[np.ndarray],
    board: BoardConfig,
    size: tuple[int, int],
    min_views: int = 10,
    max_rms: float = 1.0,
) -> Intrinsics:
    if len(views) < min_views:
        raise CalibrationError(f"{len(views)} vues valides, {min_views} minimum.")
    obj = [board_points(board)] * len(views)
    img = [v.reshape(-1, 1, 2).astype(np.float32) for v in views]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    if rms > max_rms:
        raise CalibrationError(
            f"Erreur de reprojection {rms:.2f}px > {max_rms:.2f}px : "
            "refaire la prise de vues (mire plane, nette, angles variés)."
        )
    return Intrinsics(K=K, dist=dist.ravel(), size=size, rms=float(rms))


def estimate_pose(corners: np.ndarray, board: BoardConfig, intr: Intrinsics, max_reproj_px: float = 1.5) -> Pose:
    obj = board_points(board).astype(np.float64)
    img = corners.reshape(-1, 1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise CalibrationError("solvePnP a échoué.")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
    if err > max_reproj_px:
        raise CalibrationError(f"Reprojection de la mire {err:.2f}px > {max_reproj_px:.2f}px : mire bougée ou mal détectée.")
    R_board, _ = cv2.Rodrigues(rvec)
    pose = Pose(R=R_board @ _BOARD_TO_WORLD, t=tvec.ravel(), reproj_px=err)
    if pose.center[2] <= 0:
        raise CalibrationError("Caméra située sous le plan de la mire : solution de pose inversée, "
                               "repositionner la mire ou la caméra.")
    return pose
