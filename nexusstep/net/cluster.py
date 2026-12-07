from __future__ import annotations

import ipaddress
from dataclasses import dataclass

from .pki import ROLES


@dataclass(frozen=True)
class Machine:
    host: str  # adresse IP
    port: int


@dataclass(frozen=True)
class ClusterConfig:
    """Architecture Groupée : une adresse par rôle (db = machine 1, fusion = 2, skeleton = 3, orchestrator = 4)."""
    machines: dict[str, Machine]

    def __post_init__(self) -> None:
        if set(self.machines) != set(ROLES):
            raise ValueError(f"Il faut exactement les rôles {ROLES}.")
        seen = set()
        for role, m in self.machines.items():
            ipaddress.ip_address(m.host)  # lève ValueError si ce n'est pas une IP
            if not 1 <= m.port <= 65535 or (m.host, m.port) in seen:
                raise ValueError(f"Port invalide ou adresse en double pour {role}.")
            seen.add((m.host, m.port))

    def to_dict(self) -> dict:
        return {r: {"host": m.host, "port": m.port} for r, m in self.machines.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "ClusterConfig":
        return cls({r: Machine(v["host"], int(v["port"])) for r, v in d.items()})
