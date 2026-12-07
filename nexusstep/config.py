from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CameraConfig:
    id: str
    source: int | str
    width: int | None = None
    height: int | None = None
    fps: int | None = None


@dataclass(frozen=True)
class BoardConfig:
    cols: int  # coins internes par ligne
    rows: int  # coins internes par colonne
    square_m: float

    def __post_init__(self) -> None:
        if self.cols < 3 or self.rows < 3:
            raise ValueError("La mire doit avoir au moins 3x3 coins internes.")
        if self.cols % 2 == self.rows % 2:
            raise ValueError(
                "cols et rows doivent avoir une parité différente (mire asymétrique) : "
                "sinon l'orientation de la mire est ambiguë entre les caméras."
            )
        if self.square_m <= 0:
            raise ValueError("square_m doit être > 0.")


@dataclass(frozen=True)
class GroupConfig:
    """Mode Groupé, vu de la machine 4 : où trouver la machine 1 et quels certificats présenter."""
    certs: Path
    db_host: str
    db_port: int


@dataclass(frozen=True)
class Config:
    cameras: tuple[CameraConfig, ...]
    board: BoardConfig
    calibration_dir: Path
    max_skew_ms: float = 40.0
    pose_model: Path = Path("models/yolov8n-pose.onnx")
    pose_conf: float = 0.4
    mode: str = "individual"  # individual | group
    database: Path = Path("nexusstep.db")
    group: GroupConfig | None = None

    def camera(self, cam_id: str) -> CameraConfig:
        for c in self.cameras:
            if c.id == cam_id:
                return c
        raise KeyError(f"Caméra inconnue : {cam_id}")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cameras = tuple(
        CameraConfig(
            id=str(c["id"]),
            source=c["source"] if isinstance(c["source"], int) else str(c["source"]),
            width=c.get("width"),
            height=c.get("height"),
            fps=c.get("fps"),
        )
        for c in raw["cameras"]
    )
    ids = [c.id for c in cameras]
    if len(set(ids)) != len(ids):
        raise ValueError("Les identifiants de caméras doivent être uniques.")
    if len(cameras) < 2:
        raise ValueError("Au moins 2 caméras sont nécessaires pour trianguler.")
    board = BoardConfig(**raw["board"])
    cal_dir = Path(raw.get("calibration_dir", "calibration_data"))
    if not cal_dir.is_absolute():
        cal_dir = path.parent / cal_dir
    model = Path(raw.get("pose_model", "models/yolov8n-pose.onnx"))
    if not model.is_absolute():
        model = path.parent / model
    mode = raw.get("mode", "individual")
    if mode not in ("individual", "group"):
        raise ValueError("mode doit valoir individual ou group.")
    rel = lambda v: Path(v) if Path(v).is_absolute() else path.parent / v
    group = None
    if "group" in raw:
        g = raw["group"]
        group = GroupConfig(rel(g["certs"]), str(g["db_host"]), int(g["db_port"]))
    if mode == "group" and group is None:
        raise ValueError("Le mode group exige une section group (certs, db_host, db_port).")
    return Config(cameras, board, cal_dir, float(raw.get("max_skew_ms", 40.0)), model, float(raw.get("pose_conf", 0.4)),
                  mode, rel(raw.get("database", "nexusstep.db")), group)
