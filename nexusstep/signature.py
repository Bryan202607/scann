"""Signature biométrique : clé d'empreinte, enrôlement et comparaison aux profils."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .gait import FEATURES, KIND

# Tolérance minimale par type de mesure (précision de mesure et variabilité naturelle de la marche ; simulé : faux refus simulé < 1 %) et pas de quantification de la clé.
FLOOR = {"length": 0.020, "rate": 0.25, "angle": 5.0}
QUANTUM = {"length": 0.005, "rate": 0.05, "angle": 2.0}


@dataclass(frozen=True)
class Rules:
    k: float = 3.0  # tolérance = k écarts-types d'enrôlement (au moins FLOOR) ; réglable par Fondateur/Co-fondateur


@dataclass(frozen=True)
class Profile:
    user_id: str
    mean: dict[str, float]
    std: dict[str, float]


@dataclass(frozen=True)
class Decision:
    green: bool
    user_id: str | None  # profil accepté (VERT), sinon None
    nearest: str | None  # profil le plus proche, même refusé
    rms: float  # écart quadratique moyen normalisé au profil le plus proche
    z: dict[str, float]  # écart normalisé par mesure au profil le plus proche (<= 1 : dans la tolérance)
    key: str


def _check(vec: dict[str, float]) -> None:
    missing = [n for n in FEATURES if n not in vec or not np.isfinite(vec[n])]
    if missing:
        raise ValueError(f"Mesures manquantes ou invalides : {missing}")


def signature_key(vec: dict[str, float]) -> str:
    """Clé unique (SHA-256, hex) du vecteur de mesures quantifié. Elle identifie une signature ;
    la comparaison au profil se fait sur les tolérances, pas sur l'égalité de clés (le bruit change les cases)."""
    _check(vec)
    q = ",".join(f"{n}={round(vec[n] / QUANTUM[KIND[n]])}" for n in FEATURES)
    return hashlib.sha256(q.encode("ascii")).hexdigest()


def enrol(user_id: str, walks: list[dict[str, float]]) -> Profile:
    if len(walks) < 3:
        raise ValueError("Au moins 3 marches sont nécessaires pour enrôler un profil.")
    for w in walks:
        _check(w)
    arr = np.array([[w[n] for n in FEATURES] for w in walks])
    return Profile(user_id, dict(zip(FEATURES, arr.mean(axis=0).tolist())),
                   dict(zip(FEATURES, arr.std(axis=0, ddof=1).tolist())))


def tolerance(profile: Profile, name: str, rules: Rules) -> float:
    return max(rules.k * profile.std[name], FLOOR[KIND[name]])


def compare(live: dict[str, float], profiles: list[Profile], rules: Rules = Rules()) -> Decision:
    _check(live)
    key = signature_key(live)
    best = None
    for p in profiles:
        z = {n: abs(live[n] - p.mean[n]) / tolerance(p, n, rules) for n in FEATURES}
        rms = float(np.sqrt(np.mean(np.square(list(z.values())))))
        accepted = max(z.values()) <= 1.0
        if best is None or (accepted, -rms) > (best[0], -best[1]):
            best = (accepted, rms, p.user_id, z)
    if best is None:
        return Decision(False, None, None, float("inf"), {}, key)
    accepted, rms, uid, z = best
    return Decision(accepted, uid if accepted else None, uid, rms, z, key)
