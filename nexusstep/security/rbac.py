from __future__ import annotations

from enum import Enum

from .crypto import SecurityError


class Role(str, Enum):
    FOUNDER = "fondateur"
    COFOUNDER = "co-fondateur"
    DEVELOPER = "développeur"


class Permission(str, Enum):
    MANAGE_STAFF = "gérer les comptes"
    KEYS = "renouveler les clés"
    MANAGE_CLUSTER = "architecture Groupée et sessions"
    ENROL = "enrôler / supprimer des profils"
    CALIBRATE = "valider balance et seuils"
    VALIDATE_PASSAGE = "valider un passage réel"
    AUDIT_READ = "consulter le journal d'audit"
    SIMULATE = "mode test / simulation"


_OPERATIONAL = {Permission.MANAGE_CLUSTER, Permission.ENROL, Permission.CALIBRATE, Permission.VALIDATE_PASSAGE,
                Permission.AUDIT_READ, Permission.SIMULATE}
ROLE_PERMISSIONS = {
    Role.FOUNDER: _OPERATIONAL | {Permission.MANAGE_STAFF, Permission.KEYS},
    Role.COFOUNDER: set(_OPERATIONAL),
    Role.DEVELOPER: {Permission.SIMULATE},
}


class PermissionDenied(SecurityError):
    pass
