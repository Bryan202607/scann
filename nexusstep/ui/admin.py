"""Fenêtre d'administration (Fondateur et Co-fondateur) : profils, calibration balance, comptes, architecture, journal."""
from __future__ import annotations

import time
from typing import Callable

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)
from PySide6.QtWidgets import QAbstractItemView, QHeaderView
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from ..backends import NoWalker
from ..balance import Balance
from ..gait import KIND, GaitError
from ..labels import LABELS, UNITS, fmt_balance, fmt_value
from ..net.cluster import ClusterConfig, Machine
from ..net.pki import ROLES
from ..security.rbac import Role
from ..signature import Rules, enrol
from . import theme
from .context import AppContext
from .theme import mono, sans
from .widgets import SimpleTable

STATIC = ("thigh_l", "thigh_r", "shank_l", "shank_r", "leg_l", "leg_r", "hip_width")
MACHINE_NAMES = {"db": "Machine 1 — Serveur BDD", "fusion": "Machine 2 — Fusion 3D",
                 "skeleton": "Machine 3 — Brindille", "orchestrator": "Machine 4 — Maître d'orchestre"}


class WalkCollector(QThread):
    """Recueille `count` marches mesurées (sans décision ni journal) avec l'orchestrateur fourni par `factory`."""
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, factory, count: int, timeout: float = 180.0) -> None:
        super().__init__()
        self.factory, self.count, self.timeout = factory, count, timeout

    def run(self) -> None:
        orch, walks, end = None, [], time.monotonic() + self.timeout
        try:
            self.progress.emit("Initialisation des caméras…")
            orch = self.factory()
            while len(walks) < self.count and not self.isInterruptionRequested():
                if time.monotonic() > end:
                    raise TimeoutError(f"Délai dépassé : {len(walks)}/{self.count} marches mesurées.")
                self.progress.emit(f"Marche {len(walks) + 1}/{self.count} : traverser le carré…")
                try:
                    walks.append(orch.measure_walk()[1])
                except NoWalker:
                    continue
                except GaitError as exc:
                    self.progress.emit(f"Marche ignorée ({exc}). Recommencer.")
            if len(walks) == self.count:
                self.done.emit(walks)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if orch is not None:
                orch.close()


class _Tab(QWidget):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__()
        self.win, self.admin, self.ctx = win, win.admin, win.ctx
        self.busy, self.collector = False, None
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(24, 20, 24, 20)
        self.root.setSpacing(14)

    def info(self, text: str) -> None:
        self.message.setStyleSheet(f"color: {theme.TEXT};")
        self.message.setText(text)

    def fail(self, text: str) -> None:
        self.message.setStyleSheet(f"color: {theme.RED};")
        self.message.setText(text)

    def attempt(self, fn) -> bool:
        try:
            fn()
            return True
        except Exception as exc:  # frontière de l'interface : le message de la base ou du réseau est affiché tel quel
            self.fail(str(exc))
            return False

    def confirm(self, text: str) -> bool:
        return QMessageBox.question(self, "NexusStep", text) == QMessageBox.Yes

    def collect(self, count: int, on_done: Callable[[list], None]) -> None:
        if self.busy:
            return
        if not self.win.capture_allowed():
            self.fail("Arrêter la session de contrôle avant d'utiliser les caméras.")
            return
        self.busy = True
        self.collector = WalkCollector(self.win.capture_factory, count)
        self.collector.progress.connect(self.info)
        self.collector.failed.connect(lambda m: (self.fail(m), setattr(self, "busy", False)))
        self.collector.done.connect(lambda walks: (setattr(self, "busy", False), on_done(walks)))
        self.collector.start()


class ProfilesTab(_Tab):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__(win)
        self.table = SimpleTable(["IDENTIFIANT", "ÉTAT"])
        self.root.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("Nom de la personne à enrôler")
        self.walks = QSpinBox()
        self.walks.setRange(3, 12)
        self.walks.setValue(5)
        self.walks.setSuffix(" marches")
        self.btn_enrol = QPushButton("Enrôler")
        self.btn_enrol.setObjectName("primary")
        self.btn_enrol.clicked.connect(lambda: self.enrol(self.name.text(), self.walks.value()))
        for w in (self.name, self.walks, self.btn_enrol):
            row.addWidget(w)
        self.root.addLayout(row)
        row2 = QHBoxLayout()
        self.btn_toggle = QPushButton("Activer / désactiver")
        self.btn_delete = QPushButton("Supprimer")
        self.btn_delete.setObjectName("stop")
        self.btn_toggle.clicked.connect(self.toggle)
        self.btn_delete.clicked.connect(self.delete)
        row2.addWidget(self.btn_toggle)
        row2.addWidget(self.btn_delete)
        row2.addStretch()
        self.root.addLayout(row2)
        self.root.addWidget(self.message)
        self.refresh()

    def refresh(self) -> None:
        profiles = self.admin.list_profiles()
        self.table.set_rows([[u, "actif" if a else "désactivé"] for u, a in profiles],
                            {(i, 1): (theme.GREEN if a else theme.MUTED) for i, (_, a) in enumerate(profiles)}, (0,))

    def enrol(self, name: str, count: int) -> None:
        name = name.strip()
        if not name:
            self.fail("Saisir le nom de la personne.")
            return
        if count < 3:
            self.fail("Au moins 3 marches sont nécessaires.")
            return
        balance = self.admin.get_balance() or Balance({}, {})

        def finish(walks: list) -> None:
            if self.attempt(lambda: self.admin.enrol_profile(enrol(name, [balance.apply(w) for w in walks]))):
                self.info(f"Profil « {name} » enrôlé ({count} marches).")
                self.refresh()

        self.collect(count, finish)

    def toggle(self) -> None:
        uid = self.table.selected(0)
        if uid:
            active = dict(self.admin.list_profiles())[uid]
            if self.attempt(lambda: self.admin.set_profile_active(uid, not active)):
                self.info(f"« {uid} » {'désactivé' if active else 'activé'}.")
                self.refresh()

    def delete(self) -> None:
        uid = self.table.selected(0)
        if uid and self.confirm(f"Supprimer définitivement le profil « {uid} » ?"):
            if self.attempt(lambda: self.admin.delete_profile(uid)):
                self.info(f"« {uid} » supprimé.")
                self.refresh()


class CalibrationTab(_Tab):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__(win)
        self.subjects: list = []
        self.last_walks: list = []
        self.preview: Balance | None = None
        hint = QLabel("Saisir les vraies valeurs mesurées sur la personne (mm), puis mesurer : l'application calcule la correction.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.MUTED};")
        self.root.addWidget(hint)
        self.table = QTableWidget(len(STATIC), 4)
        self.table.setHorizontalHeaderLabels(["MESURE", "VALEUR RÉELLE (mm)", "MESURÉ (mm)", "CORRECTION"])
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        for r, name in enumerate(STATIC):
            self.table.setRowHeight(r, 40)
            self._cell(r, 0, f"{LABELS[name]} ({UNITS[KIND[name]]})", False, theme.TEXT)
            self._cell(r, 1, "", True, theme.TEXT)
            self._cell(r, 2, "", False, theme.MUTED)
            self._cell(r, 3, "", False, theme.TEXT)
        self.root.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.walks = QSpinBox()
        self.walks.setRange(1, 12)
        self.walks.setValue(5)
        self.walks.setSuffix(" marches")
        self.btn_measure = QPushButton("Mesurer")
        self.btn_add = QPushButton("Ajouter comme référence")
        self.btn_save = QPushButton("Valider et enregistrer")
        self.btn_save.setObjectName("primary")
        self.btn_measure.clicked.connect(lambda: self.measure(self.walks.value()))
        self.btn_add.clicked.connect(self.add_reference)
        self.btn_save.clicked.connect(self.save)
        for w in (self.walks, self.btn_measure, self.btn_add, self.btn_save):
            row.addWidget(w)
        self.root.addLayout(row)
        rules = QHBoxLayout()
        rules.addWidget(QLabel("Seuil de tolérance (k écarts-types) :"))
        self.k = QDoubleSpinBox()
        self.k.setRange(1.0, 6.0)
        self.k.setSingleStep(0.5)
        self.k.setValue(self.admin.get_rules().k)
        self.btn_rules = QPushButton("Enregistrer le seuil")
        self.btn_rules.clicked.connect(self.save_rules)
        rules.addWidget(self.k)
        rules.addWidget(self.btn_rules)
        rules.addStretch()
        self.root.addLayout(rules)
        self.root.addWidget(self.message)
        self.show_current()

    def _cell(self, r: int, c: int, text: str, editable: bool, color: str) -> None:
        item = QTableWidgetItem(text)
        item.setFont(mono(20) if c else sans(20))
        item.setForeground(QColor(color))
        item.setTextAlignment((Qt.AlignRight if c else Qt.AlignLeft) | Qt.AlignVCenter)
        if not editable:
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, c, item)

    def show_current(self) -> None:
        self._show_corrections(self.admin.get_balance())

    def _show_corrections(self, balance: Balance | None) -> None:
        for r, name in enumerate(STATIC):
            self.table.item(r, 3).setText(fmt_balance(name, balance) if balance else "")

    def true_values(self) -> dict[str, float]:
        truth = {}
        for r, name in enumerate(STATIC):
            text = self.table.item(r, 1).text().strip().replace(",", ".")
            if text:
                try:
                    truth[name] = float(text) / 1000.0
                except ValueError:
                    raise ValueError(f"Valeur invalide pour « {LABELS[name]} » : {text}") from None
        return truth

    def measure(self, count: int) -> None:
        def done(walks: list) -> None:
            self.last_walks = walks
            for r, name in enumerate(STATIC):
                self.table.item(r, 2).setText(fmt_value(name, sum(w[name] for w in walks) / len(walks)))
            self.info(f"{len(walks)} marches mesurées. Vérifier les valeurs réelles puis « Ajouter comme référence ».")

        self.collect(count, done)

    def add_reference(self) -> None:
        try:
            truth = self.true_values()
        except ValueError as exc:
            self.fail(str(exc))
            return
        if not truth or not self.last_walks:
            self.fail("Saisir au moins une valeur réelle et mesurer d'abord.")
            return
        self.subjects.append((truth, self.last_walks))
        self.preview = Balance.fit(self.subjects)
        self._show_corrections(self.preview)
        self.last_walks = []
        self.info(f"Référence {len(self.subjects)} ajoutée. Plusieurs personnes de tailles différentes permettent d'ajuster aussi le gain.")

    def save(self) -> None:
        if self.preview is None:
            self.fail("Aucune référence : mesurer puis ajouter une référence.")
        elif self.attempt(lambda: self.admin.set_balance(self.preview)):
            self.info("Balance enregistrée : les corrections s'appliqueront aux prochains passages.")

    def save_rules(self) -> None:
        if self.attempt(lambda: self.admin.set_rules(Rules(k=self.k.value()))):
            self.info(f"Seuil enregistré : k = {self.k.value():g}.")


class AccountsTab(_Tab):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__(win)
        self.founder = self.ctx.role == Role.FOUNDER
        self.table = SimpleTable(["NOM", "RÔLE", "ÉTAT", "CLÉS"])
        self.root.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.name, self.password = QLineEdit(), QLineEdit()
        self.name.setPlaceholderText("Nom du compte")
        self.password.setPlaceholderText("Mot de passe (8 caractères minimum)")
        self.password.setEchoMode(QLineEdit.Password)
        self.role = QComboBox()
        self.role.addItem(Role.COFOUNDER.value, Role.COFOUNDER)
        self.role.addItem(Role.DEVELOPER.value, Role.DEVELOPER)
        self.btn_create = QPushButton("Créer")
        self.btn_create.setObjectName("primary")
        self.btn_create.clicked.connect(lambda: self.create(self.name.text(), self.password.text(), self.role.currentData()))
        for w in (self.name, self.password, self.role, self.btn_create):
            row.addWidget(w)
        self.root.addLayout(row)
        row2 = QHBoxLayout()
        self.btn_edit = QPushButton("Modifier les identifiants…")
        self.btn_revoke = QPushButton("Révoquer")
        self.btn_revoke.setObjectName("stop")
        self.btn_edit.clicked.connect(self.edit_dialog)
        self.btn_revoke.clicked.connect(lambda: self.revoke(self.table.selected(0)))
        row2.addWidget(self.btn_edit)
        row2.addWidget(self.btn_revoke)
        row2.addStretch()
        self.root.addLayout(row2)
        self.root.addWidget(self.message)
        if not self.founder:
            for w in (self.name, self.password, self.role, self.btn_create, self.btn_edit, self.btn_revoke):
                w.setEnabled(False)
            self.info("Seul le Fondateur peut créer, modifier ou révoquer des comptes.")
        self.refresh()

    def refresh(self) -> None:
        accounts = self.admin.list_accounts()
        rows = [[n, r, "actif" if a else "révoqué", "clés" if k else "aucune"] for n, r, a, k in accounts]
        colors = {}
        for i, (_, _, a, k) in enumerate(accounts):
            colors[(i, 2)] = theme.GREEN if a else theme.RED
            colors[(i, 3)] = theme.STEEL if k else theme.MUTED
        self.table.set_rows(rows, colors, (0,))

    def create(self, name: str, password: str, role: Role) -> None:
        if self.attempt(lambda: self.admin.create_account(name.strip(), password, role)):
            self.info(f"Compte « {name.strip()} » créé ({role.value}).")
            self.name.clear()
            self.password.clear()
            self.refresh()

    def revoke(self, name: str | None) -> None:
        if name and self.confirm(f"Révoquer le compte « {name} » ?") and self.attempt(lambda: self.admin.revoke_account(name)):
            self.info(f"Compte « {name} » révoqué.")
            self.refresh()

    def edit(self, name: str, new_name: str | None, new_password: str | None) -> None:
        if self.attempt(lambda: self.admin.set_credentials(name, new_name or None, new_password or None)):
            self.info(f"Identifiants de « {name} » mis à jour.")
            self.refresh()

    def edit_dialog(self) -> None:
        name = self.table.selected(0)
        if not name:
            return
        new_name, ok = QInputDialog.getText(self, "NexusStep", "Nouveau nom (inchangé si identique) :", text=name)
        if not ok:
            return
        new_pw, ok = QInputDialog.getText(self, "NexusStep", "Nouveau mot de passe (vide : inchangé) :", QLineEdit.Password)
        if ok:
            self.edit(name, None if new_name == name else new_name, new_pw)


class ClusterTab(_Tab):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__(win)
        hint = QLabel("Adresses IP et ports des 4 machines du mode Groupé (réseau local, derrière le switch).")
        hint.setStyleSheet(f"color: {theme.MUTED};")
        self.root.addWidget(hint)
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        self.ip, self.port = {}, {}
        current = self.admin.get_cluster()
        for i, role in enumerate(ROLES):
            m = current.machines[role] if current else Machine(f"192.168.1.{11 + i}", 7001 + i)
            self.ip[role], self.port[role] = QLineEdit(m.host), QSpinBox()
            self.port[role].setRange(1, 65535)
            self.port[role].setValue(m.port)
            self.ip[role].setFont(mono(20))
            grid.addWidget(QLabel(MACHINE_NAMES[role]), i, 0)
            grid.addWidget(self.ip[role], i, 1)
            grid.addWidget(self.port[role], i, 2)
        self.root.addLayout(grid)
        self.btn = QPushButton("Enregistrer l'architecture")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.save)
        self.root.addWidget(self.btn)
        self.root.addWidget(self.message)
        self.root.addStretch()

    def save(self) -> None:
        def go() -> None:
            self.admin.set_cluster(ClusterConfig({r: Machine(self.ip[r].text().strip(), self.port[r].value()) for r in ROLES}))

        if self.attempt(go):
            self.info("Architecture enregistrée. Les machines doivent être relancées avec ces adresses.")


class AuditTab(_Tab):
    def __init__(self, win: "AdminWindow") -> None:
        super().__init__(win)
        self.table = SimpleTable(["N°", "HEURE", "ACTEUR", "ACTION", "DÉTAIL", "SIGNATURE"], stretch=4)
        self.root.addWidget(self.table, 1)
        self.integrity = QLabel("")
        self.integrity.setWordWrap(True)
        self.integrity.setFont(mono(20))
        self.root.addWidget(self.integrity)
        row = QHBoxLayout()
        self.btn_refresh = QPushButton("Actualiser")
        self.btn_verify = QPushButton("Vérifier l'intégrité")
        self.btn_verify.setObjectName("primary")
        self.btn_keys = QPushButton("Renouveler les clés…")
        self.btn_keys.setObjectName("stop")
        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_verify.clicked.connect(self.verify)
        self.btn_keys.clicked.connect(self.rotate_dialog)
        self.btn_keys.setEnabled(self.ctx.role == Role.FOUNDER)
        for w in (self.btn_refresh, self.btn_verify, self.btn_keys):
            row.addWidget(w)
        row.addStretch()
        self.root.addLayout(row)
        self.root.addWidget(self.message)
        self.refresh()

    def refresh(self) -> None:
        try:
            entries = self.admin.read_audit(200)
        except Exception as exc:
            self.fail(f"Journal inaccessible : {exc}")
            return
        self.table.set_rows([[str(e["seq"]), e["ts"][11:19], e["actor"], e["action"], e["detail"][:70], "signée" if e["sig"] else "chaînée"]
                             for e in reversed(entries)],
                            {(i, 5): (theme.STEEL if e["sig"] else theme.MUTED) for i, e in enumerate(reversed(entries))}, (0, 1, 2))

    def verify(self) -> None:
        problems = self.admin.verify_integrity(True)
        if problems:
            self.integrity.setStyleSheet(f"color: {theme.RED};")
            self.integrity.setText("FALSIFICATION DÉTECTÉE\n" + "\n".join(f"· {p}" for p in problems[:6]))
        else:
            self.integrity.setStyleSheet(f"color: {theme.GREEN};")
            self.integrity.setText("BASE INTÈGRE — comptes, enregistrements, manifeste et journal vérifiés")

    def rotate(self, password: str) -> None:
        if self.attempt(lambda: self.admin.rotate_keys(password)):
            self.info("Clés renouvelées. Les Co-fondateurs doivent recevoir un nouveau mot de passe (onglet Comptes).")
            self.refresh()

    def rotate_dialog(self) -> None:
        pw, ok = QInputDialog.getText(self, "NexusStep", "Mot de passe du Fondateur pour renouveler les clés :", QLineEdit.Password)
        if ok and self.confirm("Renouveler les clés de signature et de chiffrement ? Les Co-fondateurs perdront l'accès aux clés."):
            self.rotate(pw)


class AdminWindow(QMainWindow):
    def __init__(self, ctx: AppContext, capture_factory, capture_allowed: Callable[[], bool] = lambda: True) -> None:
        super().__init__()
        self.ctx, self.admin = ctx, ctx.admin
        self.capture_factory, self.capture_allowed = capture_factory, capture_allowed
        self.setWindowTitle("NexusStep — Administration")
        self.resize(1500, 900)
        tabs = QTabWidget()
        self.profiles, self.calibration = ProfilesTab(self), CalibrationTab(self)
        self.accounts, self.cluster, self.audit = AccountsTab(self), ClusterTab(self), AuditTab(self)
        for tab, name in ((self.profiles, "Profils"), (self.calibration, "Calibration"), (self.accounts, "Comptes"),
                          (self.cluster, "Architecture"), (self.audit, "Journal et clés")):
            tabs.addTab(tab, name)
        self.tabs = tabs
        self.setCentralWidget(tabs)

    def closeEvent(self, event) -> None:
        for tab in (self.profiles, self.calibration):
            if tab.collector is not None and tab.collector.isRunning():
                tab.collector.requestInterruption()
                tab.collector.wait(8000)
        super().closeEvent(event)
