import cv2
import numpy as np
import pytest

from nexusstep.capture import CaptureError, MultiCapture
from nexusstep.config import CameraConfig


def _video(path, value, n=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(n):
        w.write(np.full((48, 64, 3), value, np.uint8))
    w.release()


def test_read_synced_from_files(tmp_path):
    _video(tmp_path / "a.avi", 50)
    _video(tmp_path / "b.avi", 200)
    cams = [CameraConfig("a", str(tmp_path / "a.avi")), CameraConfig("b", str(tmp_path / "b.avi"))]
    with MultiCapture(cams, max_skew_ms=1000) as cap:
        sf = cap.read_synced(timeout=5.0)
    assert set(sf.frames) == {"a", "b"}
    assert sf.frames["a"].shape == (48, 64, 3)
    assert sf.frames["a"].mean() < sf.frames["b"].mean()


def test_timeout_on_missing_source(tmp_path):
    cams = [CameraConfig("x", str(tmp_path / "absent.avi"))]
    with MultiCapture(cams, max_skew_ms=40) as cap:
        with pytest.raises(CaptureError, match="x"):
            cap.read_synced(timeout=0.5)
