from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..admin import LocalAdmin, RemoteAdmin
from ..orchestrator import Orchestrator
from ..security.rbac import Role


@dataclass
class AppContext:
    """Ce que l'interface sait faire pour l'utilisateur connecté, quel que soit le mode (Individuel ou Groupé)."""
    version: str
    mode_label: str
    username: str
    role: Role
    must_change: bool
    change_password: Callable[[str, str], None]
    make_official: Callable[[], Orchestrator] | None  # None : rôle sans droit de valider un passage réel
    make_test: Callable[[], Orchestrator]
    admin: LocalAdmin | RemoteAdmin | None = None  # None : rôle sans accès à l'administration
