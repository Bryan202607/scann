import sqlite3
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from nexusstep.admin import LocalAdmin  # noqa: E402
from nexusstep.backends import LocalSkeleton, SimulatedCapture  # noqa: E402
from nexusstep.net.cluster import ClusterConfig, Machine  # noqa: E402
from nexusstep.orchestrator import Orchestrator  # noqa: E402
from nexusstep.security import crypto  # noqa: E402
from nexusstep.security.rbac import Role  # noqa: E402
from nexusstep.security.vault import SecureDB  # noqa: E402
from nexusstep.simulation import Body, make_rig  # noqa: E402
from nexusstep.testmode import SandboxStore, build_test_orchestrator  # noqa: E402
from nexusstep.ui import theme  # noqa: E402
from nexusstep.ui.admin import STATIC, AdminWindow  # noqa: E402
from nexusstep.ui.context import AppContext  # noqa: E402

FPW, COPW = "Fondateur#2026", "Cofond#2026"


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(theme.STYLE)
    a.setFont(theme.sans(20))
    return a


def wait_for(app, cond, timeout=60.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    assert cond(), "délai dépassé"


def make_ctx(role, admin, factory):
    return AppContext("0.7.0", "INDIVIDUEL", "u", role, False, lambda o, n: None, factory, build_test_orchestrator, admin)


@pytest.fixture
def env(app, tmp_path, monkeypatch):
    monkeypatch.setattr(crypto, "KDF_COST", {"iterations": 1, "lanes": 1, "memory_cost": 64})
    db = SecureDB.initialize(tmp_path / "n.db")
    s = db.login("admin", "admin")
    db.change_own_password(s, "admin", FPW)
    admin = LocalAdmin(db, s)
    rig, rng = make_rig(), np.random.default_rng(8)
    # la personne simulée a des os 2 cm plus courts que la réalité saisie dans la calibration
    factory = lambda: Orchestrator(SandboxStore(rig, rng), SimulatedCapture(rig, Body(thigh=0.43, shank=0.41), rng), LocalSkeleton(rig))
    win = AdminWindow(make_ctx(Role.FOUNDER, admin, factory), factory)
    win.show()
    yield db, s, admin, win, factory
    win.close()


def test_enrol_toggle_delete_profile(app, env):
    db, s, admin, win, _ = env
    tab = win.profiles
    tab.enrol("", 5)
    assert "nom" in tab.message.text()
    tab.enrol("Alice", 3)
    wait_for(app, lambda: not tab.busy and admin.list_profiles())
    assert admin.list_profiles() == [("Alice", True)] and tab.table.item(0, 0).text() == "Alice" and "enrôlé" in tab.message.text()
    tab.table.selectRow(0)
    tab.toggle()
    assert admin.list_profiles() == [("Alice", False)] and tab.table.item(0, 1).text() == "désactivé"
    tab.confirm = lambda text: True
    tab.delete()
    assert admin.list_profiles() == []


def test_capture_refused_while_control_session_runs(app, env):
    db, s, admin, win, factory = env
    win.capture_allowed = lambda: False
    win.profiles.enrol("Alice", 3)
    assert "Arrêter la session" in win.profiles.message.text() and not win.profiles.busy


def test_balance_calibration_applies_plus_two_cm(app, env):
    db, s, admin, win, _ = env
    tab = win.calibration
    tab.add_reference()
    assert "mesurer" in tab.message.text()
    tab.table.item(STATIC.index("thigh_l"), 1).setText("450")  # vraie cuisse gauche : 450 mm
    tab.table.item(STATIC.index("shank_l"), 1).setText("abc")
    tab.measure(2)
    wait_for(app, lambda: not tab.busy and tab.last_walks)
    assert float(tab.table.item(STATIC.index("thigh_l"), 2).text()) == pytest.approx(430, abs=3)  # mesuré : environ 430 mm
    tab.add_reference()
    assert "invalide" in tab.message.text()
    tab.table.item(STATIC.index("shank_l"), 1).setText("")
    tab.add_reference()
    assert tab.table.item(STATIC.index("thigh_l"), 3).text().startswith("+20")  # le +2 cm du cahier des charges
    tab.save()
    assert admin.get_balance().offset["thigh_l"] == pytest.approx(0.02, abs=0.003)
    tab.k.setValue(2.5)
    tab.save_rules()
    assert admin.get_rules().k == 2.5


def test_accounts_founder_manages_cofounder_only_reads(app, env):
    db, s, admin, win, factory = env
    tab = win.accounts
    tab.create("cofond", "court", Role.COFOUNDER)
    assert "8 caractères" in tab.message.text()
    tab.create("cofond", COPW, Role.COFOUNDER)
    tab.create("dev1", "Dev#20266", Role.DEVELOPER)
    assert [r[0] for r in admin.list_accounts()] == ["admin", "cofond", "dev1"] and tab.table.rowCount() == 3
    tab.confirm = lambda text: True
    tab.revoke("dev1")
    assert tab.table.item(2, 2).text() == "révoqué"
    tab.edit("cofond", "cofond2", None)
    assert [r[0] for r in admin.list_accounts()] == ["admin", "cofond2", "dev1"]
    co = db.login("cofond2", COPW)
    co_win = AdminWindow(make_ctx(Role.COFOUNDER, LocalAdmin(db, co), factory), factory)
    assert not co_win.accounts.btn_create.isEnabled() and not co_win.audit.btn_keys.isEnabled()
    assert co_win.accounts.table.rowCount() == 3 and "Fondateur" in co_win.accounts.message.text()
    co_win.close()


def test_cluster_validation_and_save(app, env):
    db, s, admin, win, _ = env
    tab = win.cluster
    tab.ip["db"].setText("pas-une-ip")
    tab.save()
    assert tab.message.text() != "" and admin.get_cluster() is None  # refusé : rien n'est enregistré
    for i, role in enumerate(("db", "fusion", "skeleton", "orchestrator")):
        tab.ip[role].setText(f"192.168.1.{20 + i}")
        tab.port[role].setValue(7100 + i)
    tab.save()
    assert admin.get_cluster() == ClusterConfig({r: Machine(f"192.168.1.{20 + i}", 7100 + i)
                                                 for i, r in enumerate(("db", "fusion", "skeleton", "orchestrator"))})


def test_audit_integrity_and_tamper(app, env):
    db, s, admin, win, _ = env
    tab = win.audit
    tab.refresh()
    assert tab.table.rowCount() >= 3
    tab.verify()
    assert tab.integrity.text().startswith("BASE INTÈGRE")
    conn = sqlite3.connect(db.path)
    conn.execute("UPDATE accounts SET role='fondateur' WHERE username='admin'")  # attaque directe sur la base
    conn.execute("INSERT INTO records VALUES('profile','intrus',1,'00','00','00')")
    conn.commit()
    conn.close()
    tab.verify()
    assert tab.integrity.text().startswith("FALSIFICATION DÉTECTÉE") and "intrus" in tab.integrity.text()
    tab.refresh()
    assert "inaccessible" in tab.message.text()


def test_key_rotation_from_ui(app, env):
    db, s, admin, win, _ = env
    win.profiles.confirm = lambda t: True
    admin.enrol_profile(__import__("nexusstep.signature", fromlist=["enrol"]).enrol(
        "A", [{k: 1.0 + i * 0.01 for k in __import__("nexusstep.gait", fromlist=["FEATURES"]).FEATURES} for i in range(3)]))
    win.audit.rotate("mauvais")
    assert "incorrect" in win.audit.message.text()
    win.audit.rotate(FPW)
    assert "renouvelées" in win.audit.message.text() and admin.list_profiles() == [("A", True)]
    win.audit.verify()
    assert win.audit.integrity.text().startswith("BASE INTÈGRE")
