import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from nexusstep.security.crypto import AuthError  # noqa: E402
from nexusstep.security.rbac import Role  # noqa: E402
from nexusstep.testmode import build_test_orchestrator  # noqa: E402
from nexusstep.ui import theme  # noqa: E402
from nexusstep.ui.context import AppContext  # noqa: E402
from nexusstep.ui.control import ControlWindow  # noqa: E402
from nexusstep.ui.dialogs import ChangePasswordDialog, LoginDialog  # noqa: E402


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


def ctx(role=Role.FOUNDER, official=None, change=lambda o, n: None):
    return AppContext("0.6.0", "INDIVIDUEL", "admin", role, False, change, official, lambda: build_test_orchestrator(3))


def test_login_dialog_error_then_success(app):
    calls = []

    def authenticate(user, pw):
        calls.append((user, pw))
        if pw != "bon":
            raise AuthError("Identifiants invalides.")
        return "contexte"

    dlg = LoginDialog(authenticate)
    dlg.inputs[0].setText("admin")
    dlg.inputs[1].setText("faux")
    dlg._submit()
    assert dlg.error.text() == "Identifiants invalides." and dlg.inputs[1].text() == "" and dlg.result() != QDialog.Accepted
    dlg.inputs[1].setText("bon")
    dlg._submit()
    assert dlg.result() == QDialog.Accepted and dlg.result_value == "contexte" and calls[-1] == ("admin", "bon")


def test_change_password_dialog_validation(app):
    saved = []

    def change(old, new):
        if len(new) < 8:
            raise ValueError("Mot de passe : 8 caractères minimum.")
        saved.append((old, new))

    dlg = ChangePasswordDialog("admin", change, forced=True)
    dlg.inputs[0].setText("abcdefgh")
    dlg.inputs[1].setText("autre")
    dlg._submit()
    assert "différentes" in dlg.error.text() and not saved
    dlg.inputs[0].setText("court")
    dlg.inputs[1].setText("court")
    dlg._submit()
    assert "8 caractères" in dlg.error.text() and not saved
    dlg.inputs[0].setText("Fondateur#2026")
    dlg.inputs[1].setText("Fondateur#2026")
    dlg._submit()
    assert saved == [("admin", "Fondateur#2026")] and dlg.result() == QDialog.Accepted


def test_test_mode_shows_results_and_stops(app):
    win = ControlWindow(ctx(), pause=0.1)
    win.show()
    results = []
    win.btn_test.click()
    win.worker.result.connect(results.append)
    wait_for(app, lambda: win.passages >= 2)
    assert not win.banner.isHidden() and win.btn_official.isEnabled() is False  # mode test : bandeau, pas de session officielle
    first, second = results[0], results[1]
    assert first.green and first.decision.user_id == "Alice"  # première personne simulée : reconnue
    assert not second.green  # deuxième : inconnue
    assert win.verdict.text() in ("ACCÈS AUTORISÉ", "ACCÈS REFUSÉ") and win.table.item(0, 3).text() != ""
    assert win.table.item(0, 0).text().startswith("cuisse gauche")
    win.btn_test.click()  # arrêt
    wait_for(app, lambda: not win.worker.isRunning())
    app.processEvents()
    assert win.btn_test.isEnabled() and win.btn_test.text().startswith("Mode test") and win.banner.isHidden()
    win.close()


def test_developer_cannot_start_official_session(app):
    win = ControlWindow(ctx(Role.DEVELOPER, official=None))
    assert not win.btn_official.isEnabled() and win.btn_test.isEnabled()
    assert "Fondateur" in win.btn_official.toolTip()
    win.close()


def test_official_startup_failure_is_shown_and_recoverable(app):
    def boom():
        raise RuntimeError("caméras absentes")

    win = ControlWindow(ctx(official=boom))
    win.btn_official.click()
    wait_for(app, lambda: "caméras absentes" in win.status.text())
    wait_for(app, lambda: not win.worker.isRunning())
    app.processEvents()
    assert win.btn_official.isEnabled() and win.btn_official.text().startswith("Démarrer")
    win.close()


def test_official_session_hides_test_banner(app):
    win = ControlWindow(ctx(official=lambda: build_test_orchestrator(4)), pause=0.1)
    win.btn_official.click()
    assert win.banner.isHidden() and not win.btn_test.isEnabled() and win.btn_official.text().startswith("Arrêter")
    wait_for(app, lambda: win.orch is not None)
    win.btn_official.click()
    wait_for(app, lambda: not win.worker.isRunning())
    win.close()
