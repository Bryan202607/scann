"""Bout en bout : calibration enregistrée -> détections 2D simulées -> 3D -> mesures -> balance -> décision."""
import numpy as np
import pytest

from nexusstep.balance import Balance
from nexusstep.calibration.geometry import Intrinsics, Pose
from nexusstep.calibration.store import CalibrationStore
from nexusstep.fusion3d import Rig
from nexusstep.pipeline import walk_features
from nexusstep.signature import compare, enrol
from nexusstep.simulation import Body, make_rig, scale_rig, simulate_walk

A = Body()
B = Body(thigh=0.48, shank=0.46, hip_half=0.11)
C = Body(thigh=0.42, shank=0.47)
STATIC = ("thigh_l", "shank_r", "leg_l", "hip_width")


def _truth(b):
    return {"thigh_l": b.thigh, "thigh_r": b.thigh, "shank_l": b.shank, "shank_r": b.shank,
            "leg_l": b.thigh + b.shank, "leg_r": b.thigh + b.shank, "hip_width": 2 * b.hip_half}


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    rng = np.random.default_rng(11)
    true_rig = make_rig()
    biased = scale_rig(true_rig, 0.97)  # étalonnage métrique faux de 3 %

    store = CalibrationStore(tmp_path_factory.mktemp("cal"))
    for cid, c in biased.cameras.items():
        store.save_intrinsics(cid, Intrinsics(c.K, c.dist, c.size, 0.1))
        store.save_pose(cid, Pose(c.R, c.t, 0.1))
    rig = Rig.from_store(store, list(biased.cameras))

    def walk(body, balance=None):
        _, dets = simulate_walk(true_rig, body, rng)
        return walk_features(rig, dets, 24, balance)

    balance = Balance.fit([(_truth(b), [walk(b).raw for _ in range(4)]) for b in (A, B)])
    store.save_balance(balance)
    balance = store.load_balance()
    profiles = [enrol(n, [walk(b, balance).corrected for _ in range(6)]) for n, b in (("A", A), ("B", B))]
    return walk, balance, profiles


def test_balance_removes_scale_error(system):
    walk, balance, _ = system
    raw = walk(A)
    cor = walk(A, balance).corrected
    for n in ("thigh_l", "shank_r", "leg_l"):
        assert abs(raw.raw[n] - _truth(A)[n]) > 0.008  # l'erreur de 3 % est bien présente avant
    for n in STATIC:
        assert abs(cor[n] - _truth(A)[n]) < 0.004  # et corrigée après


def test_known_people_green_impostor_red(system):
    walk, balance, profiles = system
    for _ in range(3):
        assert compare(walk(A, balance).corrected, profiles).user_id == "A"
        assert compare(walk(B, balance).corrected, profiles).user_id == "B"
        assert not compare(walk(C, balance).corrected, profiles).green


def test_latency_budget(system):
    walk, balance, profiles = system
    r = walk(A, balance)
    assert r.ms_triangulation + r.ms_measure < 600
