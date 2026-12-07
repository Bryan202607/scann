"""Écran de contrôle : brindille mesurée, tableau des mesures, voyants VERT/ROUGE, clé de signature."""
from __future__ import annotations

import textwrap

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from ..balance import Balance
from ..orchestrator import AccessResult, Orchestrator
from . import theme
from .context import AppContext
from .theme import mono
from .admin import AdminWindow
from .widgets import BrindilleView, LampPair, MeasuresTable, Panel


class AccessWorker(QThread):
    """Construit l'orchestrateur, ouvre la session, enchaîne les passages, puis referme proprement."""
    ready = Signal(object)
    result = Signal(object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, factory, pause: float = 1.5) -> None:
        super().__init__()
        self.factory, self.pause = factory, pause

    def run(self) -> None:
        orch = None
        try:
            self.status.emit("Initialisation (caméras, modèle, profils)…")
            orch = self.factory()
            orch.prepare()
            orch.store.start_session()
            self.ready.emit(orch)
            self.status.emit("Session active : en attente d'un passage…")
            while not self.isInterruptionRequested():
                res = orch.run_once()
                if res is not None:
                    self.result.emit(res)
                    self.msleep(int(self.pause * 1000))
                    self.status.emit("Session active : en attente d'un passage…")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if orch is not None:
                try:
                    orch.store.stop_session()
                except Exception:
                    pass
                orch.close()


class ControlWindow(QMainWindow):
    def __init__(self, ctx: AppContext, pause: float = 1.5) -> None:
        super().__init__()
        self.ctx, self.pause = ctx, pause
        self.worker: AccessWorker | None = None
        self.orch: Orchestrator | None = None
        self.kind: str | None = None
        self.passages, self.last_result = 0, None
        self.admin_window = None
        self.setWindowTitle(f"NexusStep {ctx.version}")
        self.resize(1700, 960)
        self.setMinimumSize(1300, 820)
        self._build()
        self._set_idle()

    # ---------- construction ----------
    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(72)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(28, 0, 28, 0)
        name = QLabel("NEXUSSTEP")
        name.setStyleSheet("font-size: 32px; font-weight: bold;")
        sub = QLabel("Contrôle d'accès par analyse 3D de la démarche")
        sub.setStyleSheet(f"color: {theme.MUTED};")
        who = QLabel(f"MODE {self.ctx.mode_label}  ·  VERSION {self.ctx.version}  ·  {self.ctx.username} ({self.ctx.role.value})")
        who.setFont(mono(20))
        hl.addWidget(name)
        hl.addSpacing(24)
        hl.addWidget(sub)
        hl.addStretch()
        hl.addWidget(who)
        root.addWidget(header)

        self.banner = QLabel("MODE TEST — personnes et caméras simulées, aucune validation réelle")
        self.banner.setObjectName("banner")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.hide()
        root.addWidget(self.banner)

        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(24, 20, 24, 24)
        grid.setSpacing(18)
        left = Panel("BRINDILLE — MEMBRES INFÉRIEURS")
        self.view = BrindilleView()
        left.body.addWidget(self.view, 1)
        legend = QLabel("G = jambe gauche (ambre)   D = jambe droite (turquoise)")
        legend.setStyleSheet(f"color: {theme.MUTED}; font-size: 18px;")
        left.body.addWidget(legend)
        right = Panel("MESURES DES JAMBES")
        self.table = MeasuresTable()
        right.body.addWidget(self.table, 1)
        grid.addWidget(left, 0, 0)
        grid.addWidget(right, 0, 1)

        ctl = Panel("SESSION")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.counter = QLabel("Passages : 0")
        self.counter.setFont(mono(20))
        self.btn_official = QPushButton()
        self.btn_test = QPushButton()
        self.btn_admin = QPushButton("Administration…")
        self.btn_admin.setEnabled(self.ctx.admin is not None)
        self.btn_admin.clicked.connect(self._open_admin)
        self.btn_official.clicked.connect(lambda: self._toggle("official"))
        self.btn_test.clicked.connect(lambda: self._toggle("test"))
        ctl.body.addWidget(self.status)
        ctl.body.addWidget(self.counter)
        ctl.body.addStretch()
        ctl.body.addWidget(self.btn_official)
        ctl.body.addWidget(self.btn_test)
        ctl.body.addWidget(self.btn_admin)
        verdict = Panel()
        row = QHBoxLayout()
        self.lamps = LampPair()
        row.addWidget(self.lamps)
        col = QVBoxLayout()
        self.verdict = QLabel("EN ATTENTE")
        self._verdict_style(theme.MUTED)
        self.who = QLabel("")
        self.who.setFont(mono(24))
        self.who.setStyleSheet("font-size: 24px;")
        self.note = QLabel("")
        self.note.setFont(mono(18))
        self.note.setWordWrap(True)
        self.key_title = QLabel("CLÉ DE SIGNATURE (SHA-256)")
        self.key_title.setStyleSheet(f"color: {theme.MUTED}; font-weight: bold; font-size: 18px;")
        self.key = QLabel("")
        self.key.setFont(mono(20))
        for w in (self.verdict, self.who, self.note, self.key_title, self.key):
            col.addWidget(w)
        row.addLayout(col, 1)
        verdict.body.addLayout(row)
        grid.addWidget(ctl, 1, 0)
        grid.addWidget(verdict, 1, 1)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 6)
        grid.setRowStretch(0, 1)
        root.addWidget(body, 1)
        self.setCentralWidget(central)

    # ---------- état des boutons ----------
    def _style_button(self, btn: QPushButton, name: str) -> None:
        btn.setObjectName(name)
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _set_idle(self) -> None:
        self.kind = None
        self.banner.hide()
        self.btn_official.setText("Démarrer la session officielle")
        self.btn_official.setEnabled(self.ctx.make_official is not None)
        self.btn_official.setToolTip("" if self.ctx.make_official else "Réservé au Fondateur et au Co-fondateur")
        self._style_button(self.btn_official, "primary")
        self.btn_test.setText("Mode test (simulation isolée)")
        self.btn_test.setEnabled(True)
        self._style_button(self.btn_test, "")

    def _set_running(self, kind: str) -> None:
        self.kind = kind
        official = kind == "official"
        self.banner.setVisible(not official)
        self.btn_official.setText("Arrêter la session officielle")
        self.btn_official.setEnabled(official)
        self._style_button(self.btn_official, "stop" if official else "primary")
        self.btn_test.setText("Arrêter le mode test")
        self.btn_test.setEnabled(not official)
        self._style_button(self.btn_test, "" if official else "stop")

    def _verdict_style(self, color: str) -> None:
        self.verdict.setStyleSheet(f"color: {color}; font-size: 38px; font-weight: bold;")

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {theme.RED if error else theme.TEXT};")

    def _open_admin(self) -> None:
        if self.ctx.admin is None or self.ctx.make_official is None:
            return
        self.admin_window = AdminWindow(self.ctx, self.ctx.make_official,
                                        lambda: self.worker is None or not self.worker.isRunning())
        self.admin_window.show()

    # ---------- démarrage / arrêt ----------
    def _toggle(self, kind: str) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.btn_official.setEnabled(False)
            self.btn_test.setEnabled(False)
            self._set_status("Arrêt en cours…")
            return
        factory = self.ctx.make_official if kind == "official" else self.ctx.make_test
        if factory is None:
            return
        self.passages, self.orch = 0, None
        self.counter.setText("Passages : 0")
        self._reset_display()
        self.worker = AccessWorker(factory, self.pause)
        self.worker.status.connect(self._set_status)
        self.worker.ready.connect(lambda o: setattr(self, "orch", o))
        self.worker.result.connect(self._show)
        self.worker.failed.connect(lambda msg: self._set_status(msg, error=True))
        self.worker.finished.connect(self._finished)
        self._set_running(kind)
        self._set_status("Initialisation…")
        self.worker.start()

    def _finished(self) -> None:
        self._set_idle()
        if "Session active" in self.status.text() or "Arrêt" in self.status.text() or "Initialisation" in self.status.text():
            self._set_status("Session arrêtée.")

    def closeEvent(self, event) -> None:
        if self.admin_window is not None:
            self.admin_window.close()
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(8000)
        super().closeEvent(event)

    # ---------- affichage ----------
    def _reset_display(self) -> None:
        self.lamps.set_state(None)
        self.verdict.setText("EN ATTENTE")
        self._verdict_style(theme.MUTED)
        for w in (self.who, self.note, self.key):
            w.setText("")
        self.view.set_pose(None)
        self.table.clear_values()

    def _show(self, res: AccessResult) -> None:
        self.last_result = res
        self.passages += 1
        self.counter.setText(f"Passages : {self.passages}")
        self.lamps.set_state(res.green)
        self.verdict.setText("ACCÈS AUTORISÉ" if res.green else "ACCÈS REFUSÉ")
        self._verdict_style(theme.GREEN if res.green else theme.RED)
        d = res.decision
        self.who.setText(f"profil : {d.user_id}" if d and d.green else (f"plus proche : {d.nearest}" if d and d.nearest else ""))
        self.note.setText(res.error or "")
        self.note.setStyleSheet(f"color: {theme.RED};")
        self.key.setText("\n".join(textwrap.wrap(d.key, 32)) if d and d.key else "")
        if res.points is None or res.corrected is None:
            self.view.set_pose(None)
            self.table.clear_values()
            return
        self.view.set_pose(res.points[len(res.points) // 2], res.corrected)
        profile = next((p for p in (self.orch.profiles if self.orch else []) if p.user_id == d.nearest), None)
        self.table.set_data(res.raw, (self.orch.balance if self.orch else None) or Balance({}, {}), res.corrected, profile, d.z)
