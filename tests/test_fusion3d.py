import numpy as np

from nexusstep.simulation import Body, detect_2d, make_rig, walking_pose


def _frame(t=1.0, noise=0.5, seed=0):
    rig = make_rig()
    truth = walking_pose(Body(), t)
    return rig, truth, detect_2d(rig, truth, np.random.default_rng(seed), noise)


def test_accuracy_with_noise():
    rig, truth, dets = _frame()
    pose = rig.triangulate(dets)
    err = np.linalg.norm(pose.points - truth, axis=1) * 1000
    assert np.all(pose.views == 4)
    assert err.mean() < 10 and err.max() < 30


def test_exact_without_noise():
    rig, truth, dets = _frame(noise=0.0)
    assert np.allclose(rig.triangulate(dets).points, truth, atol=1e-4)


def test_outlier_camera_rejected():
    rig, truth, dets = _frame()
    dets["cam1"][15, :2] += [250, -120]  # cheville gauche aberrante dans une caméra
    pose = rig.triangulate(dets)
    assert pose.views[15] == 3
    assert np.linalg.norm(pose.points[15] - truth[15]) < 0.03


def test_single_view_gives_nan():
    rig, _, dets = _frame()
    for cid in ("cam1", "cam2", "cam3"):
        dets[cid][15, 2] = 0.0
    pose = rig.triangulate(dets)
    assert np.all(np.isnan(pose.points[15])) and pose.views[15] == 0
    assert np.all(np.isfinite(pose.points[14]))
