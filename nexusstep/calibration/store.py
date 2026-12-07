from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..balance import Balance
from .geometry import Intrinsics, Pose


class CalibrationStore:
    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, cam_id: str, kind: str) -> Path:
        return self.dir / f"{cam_id}.{kind}.json"

    def save_intrinsics(self, cam_id: str, i: Intrinsics) -> None:
        data = {"K": i.K.tolist(), "dist": i.dist.tolist(), "size": list(i.size), "rms": i.rms}
        self._path(cam_id, "intrinsics").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_intrinsics(self, cam_id: str) -> Intrinsics:
        p = self._path(cam_id, "intrinsics")
        if not p.exists():
            raise FileNotFoundError(f"Intrinsèques absents pour {cam_id} : lancer 'intrinsics {cam_id}'.")
        d = json.loads(p.read_text(encoding="utf-8"))
        return Intrinsics(np.array(d["K"]), np.array(d["dist"]), tuple(d["size"]), d["rms"])

    def save_pose(self, cam_id: str, pose: Pose) -> None:
        data = {"R": pose.R.tolist(), "t": pose.t.tolist(), "reproj_px": pose.reproj_px}
        self._path(cam_id, "pose").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_pose(self, cam_id: str) -> Pose:
        p = self._path(cam_id, "pose")
        if not p.exists():
            raise FileNotFoundError(f"Pose absente pour {cam_id} : lancer 'extrinsics'.")
        d = json.loads(p.read_text(encoding="utf-8"))
        return Pose(np.array(d["R"]), np.array(d["t"]), d["reproj_px"])

    def save_balance(self, balance: Balance) -> None:
        data = {"gain": balance.gain, "offset": balance.offset}
        self._path("balance", "json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_balance(self) -> Balance:
        p = self._path("balance", "json")
        if not p.exists():
            raise FileNotFoundError("Balance absente : étalonnage des mesures non effectué.")
        d = json.loads(p.read_text(encoding="utf-8"))
        return Balance(d["gain"], d["offset"])
