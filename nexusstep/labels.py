"""Libellés et formats d'affichage des mesures (partagés par l'interface et les aperçus)."""
from __future__ import annotations

from .balance import Balance
from .gait import KIND

LABELS = {
    "thigh_l": "cuisse gauche", "thigh_r": "cuisse droite", "shank_l": "tibia gauche", "shank_r": "tibia droit",
    "leg_l": "jambe gauche", "leg_r": "jambe droite", "hip_width": "largeur des hanches",
    "foot_dist_min": "écart pieds min", "foot_dist_max": "écart pieds max",
    "step_len_min": "pas min", "step_len_max": "pas max", "cadence": "cadence",
    "knee_flex_max_l": "flexion genou G max", "knee_flex_max_r": "flexion genou D max",
}
UNITS = {"length": "mm", "rate": "pas/s", "angle": "°"}


def fmt_value(name: str, v: float) -> str:
    kind = KIND[name]
    return f"{v * 1000:.1f}" if kind == "length" else (f"{v:.2f}" if kind == "rate" else f"{v:.1f}")


def fmt_balance(name: str, balance: Balance) -> str:
    g, o = balance.gain.get(name, 1.0), balance.offset.get(name, 0.0)
    if abs(g - 1.0) > 1e-9:
        return f"×{g:.3f}"
    if abs(o) < 1e-12:
        return "—"
    return f"{o * 1000:+.1f}" if KIND[name] == "length" else f"{o:+.2f}"
