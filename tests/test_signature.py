import pytest

from nexusstep.gait import FEATURES, KIND
from nexusstep.signature import FLOOR, Profile, Rules, compare, enrol, signature_key

BASE = dict(zip(FEATURES, [0.45, 0.45, 0.43, 0.43, 0.88, 0.88, 0.20, 0.205, 0.61, 0.58, 0.59, 1.8, 51.5, 51.6]))


def _walks(base, n=5, jitter=0.001):
    return [{k: v + (i - n // 2) * jitter * (1 if KIND[k] == "length" else 10) for k, v in base.items()} for i in range(n)]


def test_key_deterministic_and_sensitive():
    k = signature_key(BASE)
    assert k == signature_key(dict(BASE)) and len(k) == 64
    assert k != signature_key({**BASE, "thigh_l": BASE["thigh_l"] + 0.02})


def test_enrol_needs_three_walks():
    with pytest.raises(ValueError):
        enrol("A", _walks(BASE, 2))


def test_invalid_vector_rejected():
    with pytest.raises(ValueError):
        signature_key({k: v for k, v in BASE.items() if k != "cadence"})


def test_green_on_own_profile_red_beyond_tolerance():
    p = enrol("A", _walks(BASE))
    assert compare(BASE, [p]).green and compare(BASE, [p]).user_id == "A"
    off = {**BASE, "shank_r": BASE["shank_r"] + FLOOR["length"] * 1.5}  # une seule mesure hors tolérance
    d = compare(off, [p])
    assert not d.green and d.user_id is None and d.nearest == "A" and d.z["shank_r"] > 1


def test_rules_k_changes_tolerance():
    p = Profile("A", dict(BASE), {n: 0.02 for n in FEATURES})  # std large : 3 sigma >> plancher
    off = {**BASE, "thigh_l": BASE["thigh_l"] + 0.05}
    assert compare(off, [p], Rules(k=3.0)).green
    assert not compare(off, [p], Rules(k=1.0)).green


def test_best_of_several_profiles_and_empty_db():
    a = enrol("A", _walks(BASE))
    other = {**BASE, "thigh_l": 0.50, "thigh_r": 0.50}
    b = enrol("B", _walks(other))
    assert compare(other, [a, b]).user_id == "B"
    d = compare(BASE, [])
    assert not d.green and d.nearest is None
