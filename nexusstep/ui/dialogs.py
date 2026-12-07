from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout

from ..security.crypto import SecurityError
from .theme import RED, sans


class _Form(QDialog):
    def __init__(self, title: str, subtitle: str, fields: list[tuple[str, bool]], button: str) -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(36, 30, 36, 30)
        lay.setSpacing(12)
        head = QLabel("NEXUSSTEP")
        head.setFont(sans(34, True))
        lay.addWidget(head)
        sub = QLabel(subtitle)
        sub.setWordWrap(True)
        sub.setStyleSheet("color: #929CA9;")
        lay.addWidget(sub)
        lay.addSpacing(8)
        self.inputs: list[QLineEdit] = []
        for label, secret in fields:
            lay.addWidget(QLabel(label))
            edit = QLineEdit()
            if secret:
                edit.setEchoMode(QLineEdit.Password)
            edit.returnPressed.connect(self._submit)
            lay.addWidget(edit)
            self.inputs.append(edit)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {RED};")
        lay.addWidget(self.error)
        self.button = QPushButton(button)
        self.button.setObjectName("primary")
        self.button.clicked.connect(self._submit)
        lay.addWidget(self.button)
        self.inputs[0].setFocus()

    def _submit(self) -> None:
        raise NotImplementedError


class LoginDialog(_Form):
    def __init__(self, authenticate: Callable[[str, str], object]) -> None:
        super().__init__("NexusStep — connexion", "Contrôle d'accès par analyse 3D de la démarche",
                         [("Nom du compte", False), ("Mot de passe", True)], "Se connecter")
        self._authenticate, self.result_value = authenticate, None

    def _submit(self) -> None:
        try:
            self.result_value = self._authenticate(self.inputs[0].text(), self.inputs[1].text())
        except SecurityError as exc:
            self.error.setText(str(exc))
            self.inputs[1].clear()
            return
        except Exception as exc:  # réseau, base absente… : message lisible, la fenêtre reste ouverte
            self.error.setText(f"{type(exc).__name__}: {exc}")
            return
        self.accept()


class ChangePasswordDialog(_Form):
    def __init__(self, current_password: str, change: Callable[[str, str], None], forced: bool) -> None:
        super().__init__("NexusStep — nouveau mot de passe",
                         "Premier lancement : le mot de passe initial doit être remplacé avant toute opération." if forced
                         else "Choisir un nouveau mot de passe.",
                         [("Nouveau mot de passe (8 caractères minimum)", True), ("Confirmer", True)], "Enregistrer")
        self._current, self._change = current_password, change

    def _submit(self) -> None:
        new, again = self.inputs[0].text(), self.inputs[1].text()
        if new != again:
            self.error.setText("Les deux saisies sont différentes.")
            return
        try:
            self._change(self._current, new)
        except (SecurityError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.accept()
