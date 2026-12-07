"""Calibration « balance » : corrige chaque mesure par  corrigé = brut x gain + offset."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Balance:
    gain: dict[str, float]
    offset: dict[str, float]

    def apply(self, features: dict[str, float]) -> dict[str, float]:
        return {n: v * self.gain.get(n, 1.0) + self.offset.get(n, 0.0) for n, v in features.items()}

    @classmethod
    def fit(cls, subjects: list[tuple[dict[str, float], list[dict[str, float]]]],
            min_spread: float = 0.20) -> "Balance":
        """subjects : [(valeurs physiques réelles, [mesures brutes de plusieurs marches])] ; une personne
        (ou un étalon) par entrée. Par mesure : un seul point de référence ou valeurs réelles trop proches
        (écart relatif < min_spread, 20 % par défaut) -> offset seul (ex. 30 cm mesuré, 32 cm réel : +2 cm) ;
        sinon droite des moindres carrés (gain + offset, comme tare + étendue d'une balance).
        Le gain n'est ajusté que si les références couvrent une large plage : sur des valeurs proches,
        le bruit de mesure donnerait un gain faux (erreur d'extrapolation supérieure au gain apporté)."""
        gain: dict[str, float] = {}
        offset: dict[str, float] = {}
        for name in {n for truth, _ in subjects for n in truth}:
            pairs = [(truth[name], float(np.mean([w[name] for w in walks])))
                     for truth, walks in subjects if name in truth and walks]
            if not pairs:
                continue
            true = np.array([p[0] for p in pairs])
            meas = np.array([p[1] for p in pairs])
            spread = (true.max() - true.min()) / abs(true.mean()) if true.mean() else 0.0
            if len(pairs) == 1 or spread < min_spread:
                gain[name], offset[name] = 1.0, float(np.mean(true - meas))
            else:
                g, o = np.polyfit(meas, true, 1)
                gain[name], offset[name] = float(g), float(o)
        return cls(gain, offset)
