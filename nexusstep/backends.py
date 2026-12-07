"""Interfaces des trois services de la chaîne et leurs deux réalisations : locale (mode Individuel) et distante (mode Groupé).
Le maître d'orchestre ne voit que ces interfaces : il ne sait pas dans quel mode il tourne."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .balance import Balance
from .fusion3d import Rig
from .net.cluster import ClusterConfig
from .net.wire import Client, RemoteError
from .security.vault import SecureDB, Session
from .signature import Decision, Profile, Rules
from .simulation import Body, simulate_walk

class NoWalker(Exception):
    """Personne n'est passé dans le carré pendant le délai d'attente : ce n'est pas un refus d'accès."""


Detections = list[dict[str, np.ndarray]]  # une entrée par image : {caméra: (17, 3) x, y, score}


class StoreBackend(Protocol):  # machine 1
    def load_profiles(self) -> list[Profile]: ...
    def get_balance(self) -> Balance | None: ...
    def get_rules(self) -> Rules: ...
    def log_passage(self, decision: Decision, note: str = "") -> None: ...
    def start_session(self) -> None: ...
    def stop_session(self) -> None: ...


class CaptureBackend(Protocol):  # machine 2
    def detect_walk(self) -> tuple[Detections, float]: ...


class SkeletonBackend(Protocol):  # machine 3
    def reconstruct(self, detections: Detections, fps: float) -> np.ndarray: ...


# ---------- sérialisation JSON (jamais de désérialisation d'objets arbitraires) ----------
def profile_to_dict(p: Profile) -> dict:
    return {"user_id": p.user_id, "mean": p.mean, "std": p.std}


def profile_from_dict(d: dict) -> Profile:
    return Profile(d["user_id"], d["mean"], d["std"])


def decision_to_dict(d: Decision) -> dict:
    return {"green": d.green, "user_id": d.user_id, "nearest": d.nearest,
            "rms": d.rms if np.isfinite(d.rms) else None, "key": d.key}


def decision_from_dict(d: dict) -> Decision:
    return Decision(d["green"], d["user_id"], d["nearest"], float("inf") if d["rms"] is None else d["rms"], {}, d["key"])


def detections_to_json(dets: Detections) -> list[dict]:
    return [{cam: np.asarray(a, float).tolist() for cam, a in frame.items()} for frame in dets]


def detections_from_json(frames: list[dict]) -> Detections:
    return [{cam: np.array(a, float) for cam, a in frame.items()} for frame in frames]


def points_to_json(points: np.ndarray) -> list:
    arr = np.asarray(points, float).astype(object)
    arr[~np.isfinite(arr.astype(float))] = None  # NaN n'existe pas en JSON strict
    return arr.tolist()


def points_from_json(points: list) -> np.ndarray:
    return np.array(points, dtype=float)


# ---------- mode Individuel ----------
class LocalStore:
    def __init__(self, db: SecureDB, session: Session) -> None:
        self.db, self.session = db, session

    def load_profiles(self) -> list[Profile]:
        return self.db.load_profiles(self.session)

    def get_balance(self) -> Balance | None:
        return self.db.get_balance(self.session)

    def get_rules(self) -> Rules:
        return self.db.get_rules(self.session)

    def get_cluster(self) -> ClusterConfig | None:
        return self.db.get_cluster(self.session)

    def log_passage(self, decision: Decision, note: str = "") -> None:
        self.db.log_passage(self.session, decision, note)

    def start_session(self) -> None:
        self.db.start_session(self.session)

    def stop_session(self) -> None:
        self.db.stop_session(self.session)


class SimulatedCapture:
    """Jeu d'essai simulé (mode test) : une marche synthétique vue par les 4 caméras simulées."""

    def __init__(self, rig: Rig, body: Body, rng: np.random.Generator, noise_px: float = 1.0,
                 fps: int = 24, duration: float = 2.4) -> None:
        self.rig, self.body, self.rng, self.noise_px, self.fps, self.duration = rig, body, rng, noise_px, fps, duration

    def detect_walk(self) -> tuple[Detections, float]:
        return simulate_walk(self.rig, self.body, self.rng, self.noise_px, self.fps, self.duration)[1], float(self.fps)


class LocalSkeleton:
    def __init__(self, rig: Rig) -> None:
        self.rig = rig

    def reconstruct(self, detections: Detections, fps: float) -> np.ndarray:
        return np.stack([self.rig.triangulate(d).points for d in detections])


# ---------- mode Groupé ----------
class RemoteStore:
    def __init__(self, client: Client, token: str, role: str = "", must_change: bool = False) -> None:
        self.client, self.token, self.role, self.must_change = client, token, role, must_change

    @classmethod
    def login(cls, client: Client, username: str, password: str) -> "RemoteStore":
        r = client.call("login", username=username, password=password)
        return cls(client, r["token"], r["role"], r["must_change"])

    def change_password(self, old: str, new: str) -> None:
        self.client.call("change_password", token=self.token, old=old, new=new)
        self.must_change = False

    def start_session(self) -> None:
        self.client.call("start_session", token=self.token)

    def stop_session(self) -> None:
        self.client.call("stop_session", token=self.token)

    def load_profiles(self) -> list[Profile]:
        return [profile_from_dict(d) for d in self.client.call("load_profiles", token=self.token)]

    def get_balance(self) -> Balance | None:
        d = self.client.call("get_balance", token=self.token)
        return Balance(d["gain"], d["offset"]) if d else None

    def get_rules(self) -> Rules:
        return Rules(**self.client.call("get_rules", token=self.token))

    def get_cluster(self) -> ClusterConfig | None:
        d = self.client.call("get_cluster", token=self.token)
        return ClusterConfig.from_dict(d) if d else None

    def log_passage(self, decision: Decision, note: str = "") -> None:
        self.client.call("log_passage", token=self.token, decision=decision_to_dict(decision), note=note)

    def logout(self) -> None:
        self.client.call("logout", token=self.token)


class RemoteCapture:
    def __init__(self, client: Client) -> None:
        self.client = client

    def detect_walk(self) -> tuple[Detections, float]:
        try:
            r = self.client.call("detect_walk")
        except RemoteError as exc:
            if exc.kind == "NoWalker":
                raise NoWalker(str(exc)) from None
            raise
        return detections_from_json(r["frames"]), r["fps"]


class RemoteSkeleton:
    def __init__(self, client: Client) -> None:
        self.client = client

    def reconstruct(self, detections: Detections, fps: float) -> np.ndarray:
        return points_from_json(self.client.call("reconstruct", frames=detections_to_json(detections), fps=fps))
