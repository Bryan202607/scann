import pytest

from nexusstep.balance import Balance
from nexusstep.calibration.store import CalibrationStore


def test_spec_example_plus_two_cm():
    b = Balance.fit([({"leg_l": 0.32}, [{"leg_l": 0.30}])])
    assert b.offset["leg_l"] == pytest.approx(0.02)
    assert b.apply({"leg_l": 0.30, "cadence": 1.8}) == {"leg_l": pytest.approx(0.32), "cadence": 1.8}


def test_offset_uses_mean_of_walks():
    b = Balance.fit([({"thigh_l": 0.45}, [{"thigh_l": 0.43}, {"thigh_l": 0.45}, {"thigh_l": 0.41}])])
    assert b.offset["thigh_l"] == pytest.approx(0.02)


def test_gain_and_offset_from_two_subjects():
    # l'instrument lit 3 % trop court et 1 cm de moins
    truth = [0.40, 0.50]
    subjects = [({"thigh_l": t}, [{"thigh_l": t * 0.97 - 0.01}]) for t in truth]
    b = Balance.fit(subjects)
    for t in truth:
        assert b.apply({"thigh_l": t * 0.97 - 0.01})["thigh_l"] == pytest.approx(t, abs=1e-9)


def test_close_references_fall_back_to_offset_only():
    subjects = [({"thigh_l": t}, [{"thigh_l": t - 0.02}]) for t in (0.450, 0.452)]
    b = Balance.fit(subjects)
    assert b.gain["thigh_l"] == 1.0 and b.offset["thigh_l"] == pytest.approx(0.02)


def test_store_roundtrip(tmp_path):
    store = CalibrationStore(tmp_path)
    b = Balance({"leg_l": 1.0}, {"leg_l": 0.02})
    store.save_balance(b)
    assert store.load_balance() == b
    with pytest.raises(FileNotFoundError):
        CalibrationStore(tmp_path / "vide").load_balance()
