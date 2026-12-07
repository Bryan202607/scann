"""Machine 2 en conditions réelles : 4 caméras synchronisées, détection 2D des poses, segmentation d'une marche."""
from __future__ import annotations

import time
from collections import deque
from typing import Protocol

import numpy as np

from .backends import Detections, NoWalker
from .calibration.geometry import CalibrationError
from .capture import MultiCapture
from .config import CameraConfig
from .skeleton import INDEX

LEGS = [INDEX[f"{s}_{j}"] for s in "lr" for j in ("hip", "knee", "ankle")]


class PoseModel(Protocol):
    def detect(self, bgr: np.ndarray) -> np.ndarray | None: ...


class LiveCapture:
    """Une marche = suite d'images où les jambes d'une personne sont vues par au moins `min_cameras` caméras.
    Elle commence après `start_frames` images consécutives, finit après `end_frames` images sans personne
    (ou `max_duration` s). Hypothèse : une seule personne dans la zone (détection la plus confiante par caméra)."""

    def __init__(self, cameras: list[CameraConfig], detector: PoseModel, max_skew_ms: float,
                 expected_sizes: dict[str, tuple[int, int]] | None = None, wait_timeout: float = 2.0,
                 start_frames: int = 3, end_frames: int = 6, max_duration: float = 6.0, min_frames: int = 10,
                 min_score: float = 0.3, min_cameras: int = 2) -> None:
        self.detector, self.expected_sizes, self.wait_timeout = detector, expected_sizes or {}, wait_timeout
        self.start_frames, self.end_frames, self.max_duration = start_frames, end_frames, max_duration
        self.min_frames, self.min_score, self.min_cameras = min_frames, min_score, min_cameras
        self._cap = MultiCapture(cameras, max_skew_ms).__enter__()

    def close(self) -> None:
        self._cap.__exit__(None, None, None)

    def _present(self, kps: dict[str, np.ndarray | None]) -> bool:
        seen = sum(1 for k in kps.values() if k is not None and np.all(k[LEGS, 2] >= self.min_score))
        return seen >= self.min_cameras

    def detect_walk(self) -> tuple[Detections, float]:
        deadline = time.monotonic() + self.wait_timeout
        pre: deque = deque(maxlen=self.start_frames)
        rec: list = []
        recording, absent = False, 0
        while True:
            if not recording and time.monotonic() > deadline:
                raise NoWalker("Aucune personne détectée.")
            sf = self._cap.read_synced(timeout=2.0)  # CaptureError : caméra perdue ou désynchronisée
            kps = {}
            for cid, frame in sf.frames.items():
                size = self.expected_sizes.get(cid)
                if size and (frame.shape[1], frame.shape[0]) != tuple(size):
                    raise CalibrationError(f"{cid}: image {frame.shape[1]}x{frame.shape[0]} différente de la calibration {size[0]}x{size[1]}.")
                kps[cid] = self.detector.detect(frame)
            entry = (kps, sf.t)
            if not recording:
                pre.append(entry) if self._present(kps) else pre.clear()
                if len(pre) == self.start_frames:
                    recording, rec = True, list(pre)
                continue
            rec.append(entry)
            absent = 0 if self._present(kps) else absent + 1
            if absent >= self.end_frames or sf.t - rec[0][1] >= self.max_duration:
                break
        rec = rec[:len(rec) - absent] if absent else rec
        if len(rec) < self.min_frames:
            raise NoWalker(f"Passage trop court ({len(rec)} images).")
        empty = np.zeros((17, 3))  # score 0 : ignoré par la triangulation
        dets = [{cid: (k if k is not None else empty) for cid, k in kps.items()} for kps, _ in rec]
        return dets, (len(rec) - 1) / (rec[-1][1] - rec[0][1])
