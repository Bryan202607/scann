import sqlite3
import time

import numpy as np
import pytest

from nexusstep.balance import Balance
from nexusstep.gait import FEATURES
from nexusstep.pipeline import walk_features
from nexusstep.security import crypto, vault
from nexusstep.security.crypto import AuthError, TamperError
from nexusstep.security.rbac import PermissionDenied, Role
from nexusstep.security.vault import SecureDB
from nexusstep.signature import Rules, compare, enrol
from nexusstep.simulation import Body, make_rig, simulate_walk

FPW, COPW, DEVPW = "Fondateur#2026", "Cofond#2026", "Dev#20266"


@pytest.fixture(autouse=True)
def fast_kdf(monkeypatch):
    monkeypatch.setattr(crypto, "KDF_COST", {"iterations": 1, "lanes": 1, "memory_cost": 64})


@pytest.fixture
def db(tmp_path):
    return SecureDB.initialize(tmp_path / "nexus.db")


@pytest.fixture
def founder(db):
    s = db.login("admin", "admin")
    db.change_own_password(s, "admin", FPW)
    return s


@pytest.fixture
def staff(db, founder):
    db.create_account(founder, "cofond", COPW, Role.COFOUNDER)
    db.create_account(founder, "dev1", DEVPW, Role.DEVELOPER)
    return db.login("cofond", COPW), db.login("dev1", DEVPW)


def _vec(base=0.45):
    return dict(zip(FEATURES, [base, base, 0.43, 0.43, base + 0.43, base + 0.43, 0.20, 0.205, 0.61, 0.58, 0.59, 1.8, 51.5, 51.6]))


def _profile(uid="A", base=0.45):
    return enrol(uid, [{k: v + i * 0.001 for k, v in _vec(base).items()} for i in range(4)])


def raw_sql(db, sql, *args):
    c = sqlite3.connect(db.path)
    c.execute(sql, args)
    c.commit()
    c.close()


# ---------- comptes et clés ----------
def test_first_login_forces_change_and_rotates_keys(db):
    pub0 = db.pub
    s = db.login("admin", "admin")
    with pytest.raises(PermissionDenied, match="obligatoire"):
        db.load_profiles(s)
    with pytest.raises(ValueError):
        db.change_own_password(s, "admin", "admin")
    db.change_own_password(s, "admin", FPW)
    assert db.pub != pub0 and db.verify_integrity(deep=True) == []
    with pytest.raises(AuthError):
        db.login("admin", "admin")
    assert db.login("admin", FPW).role == Role.FOUNDER
    assert SecureDB(db.path).pub == db.pub  # l'ancre a suivi la rotation


def test_rbac_matrix(db, founder, staff):
    co, dev = staff
    assert dev.keys is None and co.keys is not None
    for call in (lambda: db.enrol_profile(dev, _profile()), lambda: db.load_profiles(dev), lambda: db.read_audit(dev),
                 lambda: db.set_rules(dev, Rules()), lambda: db.create_account(dev, "x", COPW, Role.DEVELOPER),
                 lambda: db.rotate_keys(dev, DEVPW), lambda: db.change_own_password(dev, DEVPW, "Autre#20266")):
        with pytest.raises(PermissionDenied):
            call()
    db.enrol_profile(co, _profile())
    assert [p.user_id for p in db.load_profiles(co)] == ["A"]
    db.set_balance(co, Balance({}, {"leg_l": 0.02}))
    db.set_rules(co, Rules(k=2.5))
    assert db.get_rules(co).k == 2.5 and len(db.read_audit(co)) > 3
    for call in (lambda: db.create_account(co, "y", COPW, Role.COFOUNDER), lambda: db.revoke_account(co, "dev1"),
                 lambda: db.rotate_keys(co, COPW), lambda: db.set_credentials(co, "dev1", new_password="Nouveau#2026")):
        with pytest.raises(PermissionDenied):
            call()
    assert any(e["action"] == "accès refusé" for e in db.read_audit(founder, 200))
    assert [a[3] for a in db.list_accounts(founder)] == [True, True, False]  # seul le Développeur n'a pas de clés


def test_only_staff_roles_creatable(db, founder):
    with pytest.raises(ValueError):
        db.create_account(founder, "autre", COPW, Role.FOUNDER)
    with pytest.raises(ValueError):
        db.revoke_account(founder, "admin")


def test_revoke_and_rename(db, founder, staff):
    co, _ = staff
    db.set_credentials(founder, "cofond", new_username="cofond2")
    with pytest.raises(AuthError):
        db.login("cofond", COPW)
    co2 = db.login("cofond2", COPW)
    db.revoke_account(founder, "cofond2")
    with pytest.raises(AuthError):
        db.login("cofond2", COPW)
    with pytest.raises(PermissionDenied):
        db.read_audit(co2)  # une session ouverte avant révocation est invalidée
    db.set_credentials(founder, "admin", new_username="chef")
    assert founder.username == "chef" and db.login("chef", FPW).role == Role.FOUNDER
    assert db.verify_integrity(deep=True) == []


def test_lockout(db, founder, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    for _ in range(vault.MAX_FAILURES):
        with pytest.raises(AuthError):
            db.login("admin", "faux")
    with pytest.raises(AuthError, match="verrouillé"):
        db.login("admin", FPW)
    clock[0] += vault.LOCK_SECONDS + 1
    assert db.login("admin", FPW).username == "admin"


def test_key_rotation_reissue(db, founder, staff):
    co, _ = staff
    db.enrol_profile(founder, _profile())
    db.rotate_keys(founder, FPW)
    assert [p.user_id for p in db.load_profiles(founder)] == ["A"] and db.verify_integrity(deep=True) == []
    with pytest.raises(PermissionDenied, match="expirée"):
        db.load_profiles(co)
    with pytest.raises(AuthError, match="réémettre"):
        db.login("cofond", COPW)
    with pytest.raises(AuthError):
        db.rotate_keys(founder, "mauvais")
    db.set_credentials(founder, "cofond", new_password="Reemis#2026")
    assert [p.user_id for p in db.load_profiles(db.login("cofond", "Reemis#2026"))] == ["A"]


# ---------- profils, réglages, journal ----------
def test_profiles_settings_and_decision(db, founder):
    a, b = _profile("A"), _profile("B", 0.50)
    db.enrol_profile(founder, a)
    db.enrol_profile(founder, b)
    loaded = {p.user_id: p for p in db.load_profiles(founder)}
    assert loaded["A"].mean == pytest.approx(a.mean) and loaded["B"].std == pytest.approx(b.std)
    assert compare(_vec(0.50), list(loaded.values())).user_id == "B"
    db.set_profile_active(founder, "B", False)
    assert [p.user_id for p in db.load_profiles(founder)] == ["A"]
    db.set_profile_active(founder, "B", True)
    db.delete_profile(founder, "B")
    assert [p.user_id for p in db.load_profiles(founder)] == ["A"]
    assert db.get_balance(founder) is None and db.get_rules(founder) == Rules()
    bal = Balance({"leg_l": 1.01}, {"leg_l": 0.02})
    db.set_balance(founder, bal)
    assert db.get_balance(founder) == bal
    with pytest.raises(PermissionDenied, match="session officielle"):
        db.log_passage(founder, compare(_vec(), [a]))
    db.start_session(founder)
    db.log_passage(founder, compare(_vec(), []))  # base vide : rms infini géré
    db.log_passage(founder, compare(_vec(), [a]))
    passages = [e for e in db.read_audit(founder, 200) if e["action"] == "passage"]
    assert len(passages) == 2 and db.verify_integrity(deep=True) == []


def test_data_is_encrypted_at_rest(db, founder):
    db.enrol_profile(founder, _profile("Martin-Dupont"))
    blob = open(db.path, "rb").read()
    assert b"thigh_l" not in blob and b"0.45" not in blob  # contenu chiffré
    assert db._account("dev1") is None and db._account("admin")["wrapped"] != ""


# ---------- falsification ----------
@pytest.fixture
def populated(db, founder, staff):
    db.enrol_profile(founder, _profile("A"))
    return db


def test_tamper_role_escalation(populated, founder):
    raw_sql(populated, "UPDATE accounts SET role='fondateur' WHERE username='dev1'")
    assert any("dev1" in p for p in populated.verify_integrity())
    with pytest.raises(TamperError):
        populated.login("admin", FPW)
    with pytest.raises(TamperError):
        populated.read_audit(founder)  # une session déjà ouverte est bloquée elle aussi


def test_tamper_ciphertext(populated):
    raw_sql(populated, "UPDATE records SET ct='00' || substr(ct, 3) WHERE kind='profile'")
    assert any("profile:A" in p for p in populated.verify_integrity())


def test_tamper_delete_profile(populated):
    raw_sql(populated, "DELETE FROM records WHERE kind='profile'")
    assert any("ensemble" in p for p in populated.verify_integrity())


def test_tamper_rollback_reenables_revoked_profile(populated, founder):
    c = sqlite3.connect(populated.path)
    old = c.execute("SELECT * FROM records WHERE kind='profile'").fetchone()
    c.close()
    populated.set_profile_active(founder, "A", False)
    raw_sql(populated, "UPDATE records SET rev=?, nonce=?, ct=?, sig=? WHERE kind='profile' AND id='A'", *old[2:])
    assert any("retour en arrière" in p for p in populated.verify_integrity())


def test_tamper_forged_profile(populated):
    raw_sql(populated, "INSERT INTO records VALUES('profile','intrus',1,?,?,?)", "00" * 12, "00" * 40, "00" * 64)
    problems = populated.verify_integrity()
    assert any("intrus" in p for p in problems)


def test_tamper_public_key_swap_detected_by_anchor(populated):
    attacker = crypto.Keys.generate().public().hex()
    raw_sql(populated, "UPDATE meta SET value=? WHERE key='pub'", attacker)
    with pytest.raises(TamperError, match="ancre"):
        SecureDB(populated.path)


def test_tamper_missing_anchor(populated):
    populated.anchor_path.unlink()
    with pytest.raises(TamperError):
        SecureDB(populated.path)


def test_tamper_audit_log(populated, founder):
    raw_sql(populated, "UPDATE audit SET detail='autre' WHERE seq=3")
    assert any("modifiée" in p for p in populated.verify_integrity(deep=True))


def test_tamper_audit_deletion(populated):
    raw_sql(populated, "DELETE FROM audit WHERE seq=3")
    assert any("chaîne rompue" in p for p in populated.verify_integrity(deep=True))


def test_audit_signature_forgery(populated):
    raw_sql(populated, "UPDATE audit SET sig=? WHERE seq=2", "ab" * 64)
    assert any("signature invalide" in p for p in populated.verify_integrity(deep=True))


# ---------- bout en bout avec les briques 1 à 3 ----------
def test_end_to_end_with_gait_pipeline(db, founder, staff):
    co, _ = staff
    rng = np.random.default_rng(21)
    rig = make_rig()
    A, B, C = Body(), Body(thigh=0.48, shank=0.46, hip_half=0.11), Body(thigh=0.42, shank=0.47)

    def walk(body, balance=None):
        return walk_features(rig, simulate_walk(rig, body, rng)[1], 24, balance)

    def truth(b):
        return {"thigh_l": b.thigh, "shank_l": b.shank}

    db.set_balance(founder, Balance.fit([(truth(b), [walk(b).raw for _ in range(2)]) for b in (A, B)]))
    bal = db.get_balance(co)
    for name, body in (("A", A), ("B", B)):
        db.enrol_profile(co, enrol(name, [walk(body, bal).corrected for _ in range(5)]))
    profiles, rules = db.load_profiles(co), db.get_rules(co)
    ok = compare(walk(A, bal).corrected, profiles, rules)
    ko = compare(walk(C, bal).corrected, profiles, rules)
    db.start_session(co)
    db.log_passage(co, ok)
    db.log_passage(co, ko)
    assert ok.green and ok.user_id == "A" and not ko.green
    results = [e["detail"] for e in db.read_audit(founder, 200) if e["action"] == "passage"]
    assert '"resultat":"vert"' in results[0] and '"resultat":"rouge"' in results[1]
    assert db.verify_integrity(deep=True) == []


def test_cluster_and_session_permissions(db, founder, staff):
    from nexusstep.net.cluster import ClusterConfig, Machine
    co, dev = staff
    cluster = ClusterConfig({"db": Machine("10.0.0.1", 7001), "fusion": Machine("10.0.0.2", 7002),
                             "skeleton": Machine("10.0.0.3", 7003), "orchestrator": Machine("10.0.0.4", 7004)})
    assert db.get_cluster(co) is None
    db.set_cluster(co, cluster)  # le Co-fondateur gère l'architecture
    assert db.get_cluster(founder) == cluster
    db.start_session(co)
    db.stop_session(founder)
    for call in (lambda: db.set_cluster(dev, cluster), lambda: db.start_session(dev), lambda: db.stop_session(dev)):
        with pytest.raises(PermissionDenied):
            call()
    actions = [e["action"] for e in db.read_audit(founder, 200)]
    assert "session officielle démarrée" in actions and "session officielle arrêtée" in actions
    assert db.verify_integrity(deep=True) == []
