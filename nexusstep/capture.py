from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraConfig


class CaptureError(RuntimeError):
    pass


@dataclass(frozen=True)
class SyncedFrames:
    frames: dict[str, np.ndarray]
    skew_ms: float  # écart max entre les horodatages des caméras
    t: float  # horodatage moyen (time.monotonic)


def _is_url(src: int | str) -> bool:
    return isinstance(src, str) and src.lower().startswith(("rtsp://", "http://", "https://"))


def _open(cfg: CameraConfig) -> cv2.VideoCapture | None:
    src = cfg.source
    if isinstance(src, int):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(src, backend)
    elif _is_url(src):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        cap.release()
        return None
    if isinstance(src, int):
        if cfg.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        if cfg.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        if cfg.fps:
            cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraGrabber:
    """Lit une caméra en continu dans un thread et ne conserve que la dernière image."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.last_error = ""
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"grab-{cfg.id}")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        self._thread.join(timeout=3.0)

    def snapshot(self) -> tuple[np.ndarray | None, float, int]:
        with self._lock:
            return self._frame, self._t, self._seq

    def _run(self) -> None:
        is_file = not isinstance(self.cfg.source, int) and not _is_url(self.cfg.source)
        cap = None
        period, next_t = 0.0, 0.0
        while not self._halt.is_set():
            if cap is None:
                cap = _open(self.cfg)
                if cap is None:
                    self.last_error = "ouverture impossible"
                    self._halt.wait(1.0)
                    continue
                self.last_error = ""
                period, next_t = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0), time.monotonic()
            ok, frame = cap.read()
            if ok:
                t = time.monotonic()
                with self._lock:
                    self._frame, self._t, self._seq = frame, t, self._seq + 1
                if is_file:  # un fichier vidéo est lu en temps réel, comme une caméra
                    next_t += period
                    self._halt.wait(max(0.0, next_t - time.monotonic()))
                continue
            cap.release()
            cap = None
            if is_file:
                self.last_error = "fin du fichier"
                break
            self.last_error = "flux perdu, reconnexion"
            self._halt.wait(1.0)
        if cap is not None:
            cap.release()


class MultiCapture:
    def __init__(self, cameras: list[CameraConfig] | tuple[CameraConfig, ...], max_skew_ms: float) -> None:
        self.max_skew_ms = max_skew_ms
        self._grabbers = {c.id: CameraGrabber(c) for c in cameras}
        self._last_seq = {c.id: 0 for c in cameras}

    def __enter__(self) -> "MultiCapture":
        for g in self._grabbers.values():
            g.start()
        return self

    def __exit__(self, *exc) -> None:
        for g in self._grabbers.values():
            g.stop()

    def read_synced(self, timeout: float = 2.0) -> SyncedFrames:
        """Renvoie un jeu d'images (une par caméra), nouvelles depuis le dernier appel
        et dont l'écart d'horodatage est <= max_skew_ms. Lève CaptureError sinon."""
        deadline = time.monotonic() + timeout
        while True:
            snaps = {cid: g.snapshot() for cid, g in self._grabbers.items()}
            if all(f is not None and seq > self._last_seq[cid] for cid, (f, _, seq) in snaps.items()):
                ts = [t for _, t, _ in snaps.values()]
                skew = (max(ts) - min(ts)) * 1000.0
                if skew <= self.max_skew_ms:
                    for cid, (_, _, seq) in snaps.items():
                        self._last_seq[cid] = seq
                    return SyncedFrames(
                        frames={cid: f for cid, (f, _, _) in snaps.items()},
                        skew_ms=skew,
                        t=sum(ts) / len(ts),
                    )
            if time.monotonic() >= deadline:
                raise CaptureError(self._diagnose(snaps))
            time.sleep(0.002)

    def _diagnose(self, snaps) -> str:
        problems = []
        for cid, (f, _, seq) in snaps.items():
            g = self._grabbers[cid]
            if f is None:
                problems.append(f"{cid}: aucune image ({g.last_error or 'en attente'})")
            elif seq <= self._last_seq[cid]:
                problems.append(f"{cid}: pas de nouvelle image ({g.last_error or 'flux lent'})")
        if not problems:
            problems.append(f"désynchronisation > {self.max_skew_ms:.0f} ms")
        return "Capture synchronisée impossible : " + " ; ".join(problems)
