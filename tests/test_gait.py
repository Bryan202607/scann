import numpy as np
import pytest

from nexusstep.gait import FEATURES, KIND, GaitError, measure
from nexusstep.pipeline import walk_features
from nexusstep.simulation import Body, make_rig, simulate_walk, walking_pose

BODY = Body()


def _clean(duration=2.4, fps=24):
    return np.stack([walking_pose(BODY, t) for t in np.arange(0, duration, 1 / fps)])


def test_clean_walk_matches_body():
    f = measure(_clean(), 24)
    assert list(f) == list(FEATURES)
    for s in "lr":
        assert f[f"thigh_{s}"] == pytest.approx(BODY.thigh, abs=1e-6)
        assert f[f"shank_{s}"] == pytest.approx(BODY.shank, abs=1e-6)
        assert f[f"leg_{s}"] == pytest.approx(BODY.thigh + BODY.shank, abs=1e-6)
        assert f[f"knee_flex_max_{s}"] == pytest.approx(np.degrees(0.9), abs=2.0)
    assert f["hip_width"] == pytest.approx(2 * BODY.hip_half, abs=1e-6)
    assert f["cadence"] == pytest.approx(1.8, abs=0.1)  # 2 x 0,9 Hz
    assert f["foot_dist_min"] < f["foot_dist_max"]
    assert f["step_len_min"] <= f["step_len_max"]


def test_noisy_walk_close_to_clean():
    clean = measure(_clean(), 24)
    _, dets = simulate_walk(make_rig(), BODY, np.random.default_rng(5), 1.0, randomize=False)
    noisy = walk_features(make_rig(), dets, 24).raw
    for n in FEATURES:
        tol = {"length": 0.015, "rate": 0.2, "angle": 4.0}[KIND[n]]
        assert abs(noisy[n] - clean[n]) < tol, n


def test_short_walk_rejected():
    with pytest.raises(GaitError, match="Trajet"):
        measure(_clean(duration=0.6), 24)


def test_missing_legs_rejected():
    pts = _clean()
    pts[:, 15:, :] = np.nan  # chevilles jamais triangulées
    with pytest.raises(GaitError, match="triangulées"):
        measure(pts, 24)
