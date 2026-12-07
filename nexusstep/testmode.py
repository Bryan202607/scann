"""Mode test / simulation isolée (tous rôles, dont Développeur) : personnes et caméras simulées, base en mémoire.
Aucune clé, aucune donnée de production, aucun passage réel validé."""
from __future__ import annotations

import numpy as np

from .backends import Detections, LocalSkeleton, SimulatedCapture
from .balance import Balance
from .orchestrator import Orchestrator
from .pipeline import walk_features
from .signature import Decision, Profile, Rules, enrol
from .simulation import Body, make_rig, simulate_walk

PEOPLE = {"Alice": Body(), "Bruno": Body(thigh=0.48, shank=0.46, hip_half=0.11)}
STRANGER = Body(thigh=0.42, shank=0.47)


class SandboxStore:
    """Profils simulés calculés au premier usage ; les passages sont notés en mémoire, jamais en base."""

    def __init__(self, rig, rng: np.random.Generator) -> None:
        self.rig, self.rng, self.log, self._profiles = rig, rng, [], None

    def load_profiles(self) -> list[Profile]:
        if self._profiles is None:
            walks = lambda body: [walk_features(self.rig, simulate_walk(self.rig, body, self.rng)[1], 24).raw for _ in range(4)]
            self._profiles = [enrol(name, walks(body)) for name, body in PEOPLE.items()]
        return self._profiles

    def get_balance(self) -> Balance | None:
        return None

    def get_rules(self) -> Rules:
        return Rules()

    def log_passage(self, decision: Decision, note: str = "") -> None:
        self.log.append(f"{'VERT' if decision.green else 'ROUGE'} {decision.user_id or decision.nearest or '-'} {note}".strip())

    def start_session(self) -> None:
        pass

    def stop_session(self) -> None:
        pass


class ScenarioCapture(SimulatedCapture):
    """Fait passer tour à tour Alice, un inconnu, puis Bruno."""

    def __init__(self, rig, rng: np.random.Generator) -> None:
        super().__init__(rig, STRANGER, rng)
        self._cycle, self._i = [PEOPLE["Alice"], STRANGER, PEOPLE["Bruno"]], 0

    def detect_walk(self) -> tuple[Detections, float]:
        self.body = self._cycle[self._i % len(self._cycle)]
        self._i += 1
        return super().detect_walk()


def build_test_orchestrator(seed: int | None = None) -> Orchestrator:
    rig, rng = make_rig(), np.random.default_rng(seed)
    return Orchestrator(SandboxStore(rig, rng), ScenarioCapture(rig, rng), LocalSkeleton(rig))
