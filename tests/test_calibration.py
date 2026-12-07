import cv2
import numpy as np
import pytest

from nexusstep.calibration.geometry import (
    CalibrationError, Intrinsics, board_points, calibrate_intrinsics, check_frame_size, estimate_pose,
)
from nexusstep.calibration.store import CalibrationStore
from nexusstep.config import BoardConfig
from nexusstep.simulation import SIZE, default_intrinsics, look_at, synthetic_board_views

BOARD = BoardConfig(cols=8, rows=5, square_m=0.1)
K_TRUE, DIST_TRUE = default_intrinsics()
INTR = Intrinsics(K_TRUE, DIST_TRUE, SIZE, 0.0)


def _corners_from(C):
    """Coins de la mire (à plat au sol, Z haut) vus par une caméra en C visant l'origine."""
    R, t = look_at(np.asarray(C, float), np.zeros(3))
    obj_w = board_points(BOARD) * np.array([1, -1, 1], np.float32)
    pts, _ = cv2.projectPoints(obj_w, cv2.Rodrigues(R)[0], t, K_TRUE, DIST_TRUE)
    return pts.reshape(-1, 2).astype(np.float32), R


def test_intrinsics_recovered():
    views = synthetic_board_views(BOARD, K_TRUE, DIST_TRUE, SIZE, 15, 0.1, np.random.default_rng(1))
    intr = calibrate_intrinsics(views, BOARD, SIZE)
    assert intr.rms < 0.3
    assert intr.K[0, 0] == pytest.approx(800, rel=0.02)


def test_too_few_views():
    with pytest.raises(CalibrationError):
        calibrate_intrinsics([np.zeros((40, 2), np.float32)] * 3, BOARD, SIZE)


def test_rms_too_high_rejected():
    rng = np.random.default_rng(2)
    views = synthetic_board_views(BOARD, K_TRUE, DIST_TRUE, SIZE, 12, 3.0, rng)  # bruit énorme
    with pytest.raises(CalibrationError):
        calibrate_intrinsics(views, BOARD, SIZE)


def test_pose_in_world_frame_z_up():
    C = np.array([2.5, 2.0, 1.5])
    pts, R_true = _corners_from(C)
    pose = estimate_pose(pts, BOARD, INTR)
    assert np.allclose(pose.center, C, atol=1e-3)
    assert np.allclose(pose.R, R_true, atol=1e-3)
    assert pose.reproj_px < 0.01


def test_pose_rejected_when_board_moved():
    pts, _ = _corners_from([2.5, 2.0, 1.5])
    pts[:20] += 6.0  # une partie des coins mal détectée
    with pytest.raises(CalibrationError):
        estimate_pose(pts, BOARD, INTR)


def test_pose_rejected_under_floor():
    pts, _ = _corners_from([2.5, 2.0, -1.5])
    with pytest.raises(CalibrationError):
        estimate_pose(pts, BOARD, INTR)


def test_frame_size_mismatch():
    check_frame_size((720, 1280, 3), INTR, "cam0")
    with pytest.raises(CalibrationError, match="cam0"):
        check_frame_size((1080, 1920, 3), INTR, "cam0")


def test_store_roundtrip(tmp_path):
    store = CalibrationStore(tmp_path)
    pts, _ = _corners_from([2.5, 2.0, 1.5])
    pose = estimate_pose(pts, BOARD, INTR)
    store.save_intrinsics("c", INTR)
    store.save_pose("c", pose)
    assert np.allclose(store.load_intrinsics("c").K, K_TRUE)
    assert np.allclose(store.load_pose("c").R, pose.R)
    with pytest.raises(FileNotFoundError):
        store.load_pose("absente")
