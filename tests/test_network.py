import ssl
import time

import numpy as np
import pytest

from nexusstep.backends import (LocalSkeleton, LocalStore, RemoteStore, SimulatedCapture, detections_from_json,
                                detections_to_json, points_from_json, points_to_json)
from nexusstep.balance import Balance
from nexusstep.net import pki, wire
from nexusstep.net.cluster import ClusterConfig, Machine
from nexusstep.net.services import CaptureService, DbService, SkeletonService
from nexusstep.net.wire import Client, NetError, RemoteError, Server
from nexusstep.orchestrator import Orchestrator, build_group
from nexusstep.pipeline import walk_features
from nexusstep.security import crypto
from nexusstep.security.rbac import Role
from nexusstep.security.vault import SecureDB
from nexusstep.signature import enrol
from nexusstep.simulation import Body, make_rig, simulate_walk

LOCAL = "127.0.0.1"
A, B, C = Body(), Body(thigh=0.48, shank=0.46, hip_half=0.11), Body(thigh=0.42, shank=0.47)


@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    root = tmp_path_factory.mktemp("pki")
    pki.create_ca(root / "ca")
    for role in pki.ROLES:
        pki.issue_node(root / "ca", root / role, role, LOCAL)
    pki.create_ca(root / "rogue-ca")
    pki.issue_node(root / "rogue-ca", root / "rogue", "orchestrator", LOCAL)
    pki.issue_node(root / "ca", root / "elsewhere", "orchestrator", "10.9.9.9")  # certificat pour une autre adresse
    return root


@pytest.fixture(scope="module")
def population():
    """Étalonnage et profils calculés une seule fois (les marches simulées sont la partie lente)."""
    rig, rng = make_rig(), np.random.default_rng(31)

    def walk(body, bal=None):
        return walk_features(rig, simulate_walk(rig, body, rng)[1], 24, bal)

    truth = lambda b: {"thigh_l": b.thigh, "shank_l": b.shank}
    bal = Balance.fit([(truth(b), [walk(b).raw for _ in range(2)]) for b in (A, B)])
    return bal, [enrol(n, [walk(b, bal).corrected for _ in range(4)]) for n, b in (("A", A), ("B", B))]


@pytest.fixture
def group(certs, tmp_path, monkeypatch, population):
    monkeypatch.setattr(crypto, "KDF_COST", {"iterations": 1, "lanes": 1, "memory_cost": 64})
    rig = make_rig()
    db = SecureDB.initialize(tmp_path / "nexus.db")
    s = db.login("admin", "admin")
    db.change_own_password(s, "admin", "Fondateur#2026")
    bal, profiles = population
    db.set_balance(s, bal)
    for p in profiles:
        db.enrol_profile(s, p)

    capture = SimulatedCapture(rig, A, np.random.default_rng(5))
    servers = {
        "db": Server(LOCAL, 0, pki.server_context(certs / "db"), DbService(db).handlers(), {"orchestrator"}),
        "fusion": Server(LOCAL, 0, pki.server_context(certs / "fusion"), CaptureService(capture).handlers(), {"orchestrator"}),
        "skeleton": Server(LOCAL, 0, pki.server_context(certs / "skeleton"), SkeletonService(LocalSkeleton(rig)).handlers(), {"orchestrator"}),
    }
    for sv in servers.values():
        sv.start()
    ports = {r: sv.port for r, sv in servers.items()}
    db.set_cluster(s, ClusterConfig({"db": Machine(LOCAL, ports["db"]), "fusion": Machine(LOCAL, ports["fusion"]),
                                     "skeleton": Machine(LOCAL, ports["skeleton"]), "orchestrator": Machine(LOCAL, 1)}))
    db.start_session(s)
    yield db, s, servers, capture, rig, certs
    for sv in servers.values():
        sv.stop()


def _orch(group, **kw):
    db, s, servers, capture, rig, certs = group
    o = build_group(certs / "orchestrator", LOCAL, servers["db"].port, "admin", "Fondateur#2026", **kw)
    o.prepare()
    return o


# ---------- bout en bout ----------
def test_group_mode_end_to_end(group):
    db, s, servers, capture, *_ = group
    o = _orch(group)
    for body, green, who in ((A, True, "A"), (B, True, "B"), (C, False, None)):
        capture.body = body
        r = o.run_once()
        assert r.error is None and r.green is green and r.decision.user_id == who
        assert set(r.ms) == {"capture", "skeleton", "decision", "log"}
    results = [e["detail"] for e in db.read_audit(s, 300) if e["action"] == "passage"]
    assert len(results) == 3 and '"resultat":"rouge"' in results[2]
    assert db.verify_integrity(deep=True) == []


def test_individual_and_group_modes_give_same_decision(group):
    db, s, servers, capture, rig, certs = group
    capture.rng = np.random.default_rng(77)
    capture.body = A
    remote = _orch(group).run_once()
    local = Orchestrator(LocalStore(db, s), SimulatedCapture(rig, A, np.random.default_rng(77)), LocalSkeleton(rig))
    local.prepare()
    alone = local.run_once()
    assert remote.decision.user_id == alone.decision.user_id == "A"
    assert remote.decision.z == alone.decision.z and remote.decision.key == alone.decision.key


# ---------- pannes : refus par défaut ----------
def test_machine_down_means_red_and_logged(group):
    db, s, servers, capture, *_ = group
    o = _orch(group)
    servers["skeleton"].stop()
    r = o.run_once()
    assert not r.green and "M3 brindille" in r.error
    last = [e for e in db.read_audit(s, 300) if e["action"] == "passage"][-1]["detail"]
    assert '"resultat":"rouge"' in last and "erreur" in last


def test_slow_machine_times_out(group):
    db, s, servers, capture, *_ = group
    o = _orch(group, call_timeout=0.3)
    servers["fusion"].handlers["detect_walk"] = lambda a, p: time.sleep(1.0)
    r = o.run_once()
    assert not r.green and "délai dépassé" in r.error


def test_no_official_session_blocks_validation(group):
    db, s, *_ = group
    o = _orch(group)
    db.stop_session(s)
    r = o.run_once()
    assert not r.green and r.decision is not None and "journalisation impossible" in r.error


def test_developer_account_cannot_read_production(group):
    db, s, servers, capture, rig, certs = group
    db.create_account(s, "dev1", "Dev#20266", Role.DEVELOPER)
    client = Client(LOCAL, servers["db"].port, pki.client_context(certs / "orchestrator"))
    store = RemoteStore.login(client, "dev1", "Dev#20266")
    with pytest.raises(RemoteError, match="PermissionDenied"):
        store.load_profiles()
    with pytest.raises(RemoteError, match="PermissionError"):
        RemoteStore(client, "jeton-invente").load_profiles()


# ---------- transport ----------
def test_untrusted_certificate_rejected(group):
    db, s, servers, capture, rig, certs = group
    for who in ("rogue", "elsewhere"):  # autre autorité / certificat pour une autre IP
        with pytest.raises(NetError):
            Client(LOCAL, servers["db"].port, pki.client_context(certs / who)).call("get_rules", token="x")


def test_wrong_role_rejected(group):
    db, s, servers, capture, rig, certs = group
    with pytest.raises(RemoteError, match="rôle non autorisé"):
        Client(LOCAL, servers["db"].port, pki.client_context(certs / "fusion")).call("get_rules", token="x")


def test_unknown_operation_and_unreachable_machine(group):
    db, s, servers, capture, rig, certs = group
    ctx = pki.client_context(certs / "orchestrator")
    with pytest.raises(RemoteError, match="inconnue"):
        Client(LOCAL, servers["db"].port, ctx).call("drop_database")
    with pytest.raises(NetError, match="injoignable"):
        Client(LOCAL, 1, ctx, "M9", connect_timeout=0.3).call("x")


def test_tls13_minimum_and_oversized_message(group, monkeypatch):
    db, s, servers, capture, rig, certs = group
    assert pki.client_context(certs / "orchestrator").minimum_version == ssl.TLSVersion.TLSv1_3
    monkeypatch.setattr(wire, "MAX_MESSAGE", 1000)
    with pytest.raises(NetError, match="volumineux"):
        Client(LOCAL, servers["skeleton"].port, pki.client_context(certs / "orchestrator")).call("reconstruct", frames=["x" * 5000], fps=24)


# ---------- briques unitaires ----------
def test_json_codecs_roundtrip():
    pts = np.random.default_rng(1).normal(size=(5, 17, 3))
    pts[2, 4] = np.nan
    back = points_from_json(points_to_json(pts))
    assert np.array_equal(np.isnan(back), np.isnan(pts)) and np.allclose(back[~np.isnan(back)], pts[~np.isnan(pts)])
    dets = [{"cam0": np.ones((17, 3)), "cam1": np.zeros((17, 3))}]
    assert np.array_equal(detections_from_json(detections_to_json(dets))[0]["cam0"], dets[0]["cam0"])


def test_cluster_config_validation():
    ok = {"db": Machine("10.0.0.1", 7001), "fusion": Machine("10.0.0.2", 7002),
          "skeleton": Machine("10.0.0.3", 7003), "orchestrator": Machine("10.0.0.4", 7004)}
    assert ClusterConfig.from_dict(ClusterConfig(ok).to_dict()) == ClusterConfig(ok)
    for bad in ({**ok, "db": Machine("pas-une-ip", 1)}, {**ok, "fusion": Machine("10.0.0.1", 7001)},
                {k: v for k, v in ok.items() if k != "db"}, {**ok, "db": Machine("10.0.0.1", 70000)}):
        with pytest.raises(ValueError):
            ClusterConfig(bad)


def test_pki_role_in_certificate(certs):
    assert pki.peer_role.__name__ == "peer_role" and (certs / "db" / "node.crt").exists()
    with pytest.raises(ValueError):
        pki.issue_node(certs / "ca", certs / "x", "pirate", LOCAL)


def test_remote_first_login_password_change_and_session(certs, tmp_path, monkeypatch):
    monkeypatch.setattr(crypto, "KDF_COST", {"iterations": 1, "lanes": 1, "memory_cost": 64})
    db = SecureDB.initialize(tmp_path / "n.db")
    sv = Server(LOCAL, 0, pki.server_context(certs / "db"), DbService(db).handlers(), {"orchestrator"}).start()
    try:
        client = Client(LOCAL, sv.port, pki.client_context(certs / "orchestrator"))
        store = RemoteStore.login(client, "admin", "admin")
        assert store.must_change and store.role == "fondateur"
        with pytest.raises(RemoteError, match="obligatoire"):
            store.load_profiles()
        store.change_password("admin", "Fondateur#2026")
        assert not store.must_change and RemoteStore.login(client, "admin", "Fondateur#2026").must_change is False
        store.start_session()
        store.stop_session()
        actions = [e["action"] for e in db.read_audit(db.login("admin", "Fondateur#2026"), 50)]
        assert "session officielle démarrée" in actions and "session officielle arrêtée" in actions
    finally:
        sv.stop()


def test_remote_admin_matches_local_rules(group):
    from nexusstep.admin import RemoteAdmin
    from nexusstep.net.wire import RemoteError
    db, s, servers, capture, rig, certs = group
    db.create_account(s, "cofond", "Cofond#2026", Role.COFOUNDER)
    db.create_account(s, "dev1", "Dev#20266", Role.DEVELOPER)
    client = Client(LOCAL, servers["db"].port, pki.client_context(certs / "orchestrator"))
    founder = RemoteStore.login(client, "admin", "Fondateur#2026")
    admin = RemoteAdmin(client, founder.token)
    assert [p[0] for p in admin.list_profiles()] == ["A", "B"] and admin.get_rules().k == 3.0
    admin.set_profile_active("B", False)
    assert dict(admin.list_profiles())["B"] is False
    admin.create_account("autre", "Autre#2026", Role.DEVELOPER)
    assert "autre" in [a[0] for a in admin.list_accounts()]
    cluster = ClusterConfig({"db": Machine("10.1.0.1", 7001), "fusion": Machine("10.1.0.2", 7002),
                             "skeleton": Machine("10.1.0.3", 7003), "orchestrator": Machine("10.1.0.4", 7004)})
    admin.set_cluster(cluster)
    assert admin.get_cluster() == cluster and admin.verify_integrity(True) == [] and len(admin.read_audit(50)) > 3
    co = RemoteAdmin(client, RemoteStore.login(client, "cofond", "Cofond#2026").token)
    assert co.list_profiles()  # le Co-fondateur gère les profils
    with pytest.raises(RemoteError, match="PermissionDenied"):
        co.create_account("x", "Autre#2026", Role.DEVELOPER)  # mais pas les comptes
    dev = RemoteAdmin(client, RemoteStore.login(client, "dev1", "Dev#20266").token)
    with pytest.raises(RemoteError, match="PermissionDenied"):
        dev.list_profiles()
    with pytest.raises(RemoteError, match="inconnue"):
        admin._call("drop_database")
