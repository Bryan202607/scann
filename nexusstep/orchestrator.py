"""Machine 4 : maître d'orchestre. Un passage = capture -> brindille 3D -> mesures -> balance -> décision -> journal.
Refus par défaut : toute erreur (réseau, mesure, base) donne le voyant ROUGE."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backends import (CaptureBackend, LocalSkeleton, NoWalker, RemoteCapture, RemoteSkeleton, RemoteStore,
                       SkeletonBackend, StoreBackend)
from .balance import Balance
from .calibration.store import CalibrationStore
from .config import Config
from .fusion3d import Rig
from .gait import measure
from .live import LiveCapture
from .net import pki
from .net.wire import Client
from .pose2d import PoseDetector
from .signature import Decision, Profile, compare


@dataclass(frozen=True)
class AccessResult:
    green: bool
    decision: Decision | None
    error: str | None
    ms: dict[str, float]
    points: np.ndarray | None = None  # brindille 3D du passage (F, 17, 3)
    raw: dict[str, float] | None = None
    corrected: dict[str, float] | None = None


class Orchestrator:
    def __init__(self, store: StoreBackend, capture: CaptureBackend, skeleton: SkeletonBackend) -> None:
        self.store, self.capture, self.skeleton = store, capture, skeleton
        self._ctx = None

    @property
    def balance(self) -> Balance | None:
        return self._ctx[1] if self._ctx else None

    @property
    def profiles(self) -> list[Profile]:
        return self._ctx[0] if self._ctx else []

    def prepare(self) -> None:
        """À appeler au lancement d'une session et après toute modification des profils ou réglages."""
        self._ctx = (self.store.load_profiles(), self.store.get_balance(), self.store.get_rules())

    def close(self) -> None:
        getattr(self.capture, "close", lambda: None)()

    def measure_walk(self) -> tuple[np.ndarray, dict[str, float]]:
        """Une marche mesurée sans décision ni journal (enrôlement, étalonnage). Lève NoWalker si personne n'est passé."""
        detections, fps = self.capture.detect_walk()
        points = self.skeleton.reconstruct(detections, fps)
        return points, measure(points, fps)

    def run_once(self) -> AccessResult | None:
        """None si personne n'est passé (ce n'est pas un refus). Sinon le résultat du passage."""
        ms: dict[str, float] = {}
        t0 = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t0
            now = time.perf_counter()
            ms[name] = (now - t0) * 1000
            t0 = now

        try:
            if self._ctx is None:
                raise RuntimeError("Session non préparée : appeler prepare().")
            profiles, balance, rules = self._ctx
            detections, fps = self.capture.detect_walk()
            lap("capture")
            points = self.skeleton.reconstruct(detections, fps)
            lap("skeleton")
            raw = measure(points, fps)
            corrected = balance.apply(raw) if balance else raw
            decision = compare(corrected, profiles, rules)
            lap("decision")
        except NoWalker:
            return None
        except Exception as exc:  # refus par défaut, y compris pour une erreur imprévue
            error = f"{type(exc).__name__}: {exc}"
            try:
                self.store.log_passage(Decision(False, None, None, float("inf"), {}, ""), f"erreur : {error}"[:300])
            except Exception:
                pass  # la base peut être la cause de l'erreur ; le refus est déjà acquis
            return AccessResult(False, None, error, ms)
        try:
            self.store.log_passage(decision)
            lap("log")
        except Exception as exc:  # pas de passage validé sans trace au journal
            return AccessResult(False, decision, f"journalisation impossible : {exc}", ms, points, raw, corrected)
        return AccessResult(decision.green, decision, None, ms, points, raw, corrected)


def orchestrator_from_store(tls_context, store: RemoteStore, call_timeout: float = 10.0) -> Orchestrator:
    """Mode Groupé : lit l'architecture déclarée sur la machine 1 puis relie les machines 2 et 3."""
    cluster = store.get_cluster()
    if cluster is None:
        raise ValueError("Architecture Groupée non déclarée dans la base.")
    m2, m3 = cluster.machines["fusion"], cluster.machines["skeleton"]
    return Orchestrator(store,
                        RemoteCapture(Client(m2.host, m2.port, tls_context, "M2 fusion 3D", call_timeout=call_timeout)),
                        RemoteSkeleton(Client(m3.host, m3.port, tls_context, "M3 brindille", call_timeout=call_timeout)))


def build_group(node_dir: Path, db_host: str, db_port: int, username: str, password: str,
                call_timeout: float = 10.0) -> Orchestrator:
    ctx = pki.client_context(node_dir)
    store = RemoteStore.login(Client(db_host, db_port, ctx, "M1 base de données", call_timeout=call_timeout), username, password)
    return orchestrator_from_store(ctx, store, call_timeout)


def live_capture(cfg: Config, rig: Rig) -> LiveCapture:
    """Machine 2 : caméras de la configuration + modèle de pose ; images vérifiées à la résolution de calibration."""
    sizes = {cid: cam.size for cid, cam in rig.cameras.items()}
    return LiveCapture(list(cfg.cameras), PoseDetector(cfg.pose_model, cfg.pose_conf), cfg.max_skew_ms, sizes)


def build_individual(cfg: Config, store: StoreBackend) -> Orchestrator:
    """Mode Individuel : tout sur cette machine (caméras, modèle, calibration enregistrée)."""
    rig = Rig.from_store(CalibrationStore(cfg.calibration_dir), [c.id for c in cfg.cameras])
    return Orchestrator(store, live_capture(cfg, rig), LocalSkeleton(rig))
