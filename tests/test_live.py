import cv2
import numpy as np
import pytest

from nexusstep.backends import NoWalker
from nexusstep.calibration.geometry import CalibrationError
from nexusstep.capture import CaptureError
from nexusstep.config import CameraConfig
from nexusstep.live import LiveCapture
from nexusstep.orchestrator import Orchestrator


def _video(path, pattern, fps=60):
    """pattern : liste de 0 (zone vide) ou 200 (personne) : une valeur par image."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for v in pattern:
        w.write(np.full((48, 64, 3), v, np.uint8))
    w.release()


class FakeDetector:
    """Voit une personne (17 points, score 0,9) dans les images claires, personne dans les images sombres."""

    def detect(self, bgr):
        return np.column_stack([np.linspace(10, 50, 17), np.linspace(5, 40, 17), np.full(17, 0.9)]) if bgr.mean() > 100 else None


def _cams(tmp_path, pattern, n=2):
    cams = []
    for i in range(n):
        _video(tmp_path / f"c{i}.avi", pattern)
        cams.append(CameraConfig(f"c{i}", str(tmp_path / f"c{i}.avi")))
    return cams


def test_walk_is_segmented_from_empty_zone(tmp_path):
    cap = LiveCapture(_cams(tmp_path, [0] * 20 + [200] * 50 + [0] * 20), FakeDetector(), max_skew_ms=100, wait_timeout=3.0)
    try:
        dets, fps = cap.detect_walk()
    finally:
        cap.close()
    assert 35 <= len(dets) <= 51  # la marche seulement, pas la zone vide avant et après
    assert 40 < fps < 75
    assert set(dets[0]) == {"c0", "c1"} and dets[0]["c0"].shape == (17, 3) and dets[0]["c0"][:, 2].min() > 0.5


def test_nobody_is_not_a_refusal(tmp_path):
    cap = LiveCapture(_cams(tmp_path, [0] * 40), FakeDetector(), max_skew_ms=100, wait_timeout=0.4)
    try:
        with pytest.raises(NoWalker):
            cap.detect_walk()
    finally:
        cap.close()


def test_too_short_pass_ignored(tmp_path):
    cap = LiveCapture(_cams(tmp_path, [0] * 10 + [200] * 5 + [0] * 30), FakeDetector(), max_skew_ms=100, wait_timeout=3.0)
    try:
        with pytest.raises(NoWalker, match="trop court"):
            cap.detect_walk()
    finally:
        cap.close()


def test_resolution_mismatch_refused(tmp_path):
    cap = LiveCapture(_cams(tmp_path, [200] * 40), FakeDetector(), max_skew_ms=100, expected_sizes={"c0": (1280, 720)})
    try:
        with pytest.raises(CalibrationError, match="c0"):
            cap.detect_walk()
    finally:
        cap.close()


def test_lost_camera_raises(tmp_path):
    cams = [CameraConfig("x", str(tmp_path / "absent.avi")), CameraConfig("y", str(tmp_path / "absent2.avi"))]
    cap = LiveCapture(cams, FakeDetector(), max_skew_ms=100)
    try:
        with pytest.raises(CaptureError):
            cap.detect_walk()
    finally:
        cap.close()


def test_orchestrator_ignores_empty_zone_without_logging():
    class Store:
        logged = []
        def load_profiles(self): return []
        def get_balance(self): return None
        def get_rules(self):
            from nexusstep.signature import Rules
            return Rules()
        def log_passage(self, d, note=""): self.logged.append(d)

    class Nobody:
        def detect_walk(self): raise NoWalker("vide")

    o = Orchestrator(Store(), Nobody(), None)
    o.prepare()
    assert o.run_once() is None and Store.logged == []
