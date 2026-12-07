from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger(__name__)

# CUDA pour Nvidia si disponible ; DirectML couvre Nvidia et AMD sous Windows ; CPU en dernier recours.
_PREFERRED = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
_FEATURES = 5 + 17 * 3  # cx, cy, w, h, score + 17 x (x, y, visibilité)


class PoseDetector:
    """YOLOv8-pose (ONNX) : renvoie les 17 articulations (x, y, score) de la personne la plus confiante."""

    def __init__(self, model_path: str | Path, conf: float = 0.4, default_size: int = 640) -> None:
        self.conf = conf
        self._session, self.provider, self._size, self._dtype = self._open(Path(model_path), default_size)
        self._input = self._session.get_inputs()[0].name
        log.info("pose2d: modèle %s sur %s", Path(model_path).name, self.provider)

    @staticmethod
    def _open(path: Path, default_size: int):
        if not path.exists():
            raise FileNotFoundError(f"Modèle de pose introuvable : {path} (voir README, export ONNX).")
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False  # requis par DirectML, sans effet sur CPU/CUDA
        available = ort.get_available_providers()
        chain = [p for p in _PREFERRED if p in available]
        if "CPUExecutionProvider" not in chain:
            chain.append("CPUExecutionProvider")
        last: Exception | None = None
        for prov in chain:
            try:
                sess = ort.InferenceSession(str(path), opts, providers=[prov])
                inp = sess.get_inputs()[0]
                size = inp.shape[2] if isinstance(inp.shape[2], int) else default_size
                dtype = np.float16 if "float16" in inp.type else np.float32
                sess.run(None, {inp.name: np.zeros((1, 3, size, size), dtype)})  # échoue ici si le GPU manque de mémoire
                return sess, sess.get_providers()[0], size, dtype
            except Exception as exc:  # fournisseur absent, pilote défaillant ou VRAM insuffisante
                log.warning("pose2d: %s inutilisable (%s), essai suivant", prov, exc)
                last = exc
        raise RuntimeError(f"Aucun fournisseur d'exécution ONNX utilisable : {last}") from last

    def _letterbox(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        scale = min(self._size / h, self._size / w)
        nw, nh = round(w * scale), round(h * scale)
        px, py = (self._size - nw) // 2, (self._size - nh) // 2
        canvas = np.full((self._size, self._size, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None]).astype(self._dtype) / 255
        return blob, scale, px, py

    def detect(self, bgr: np.ndarray) -> np.ndarray | None:
        """(17, 3) en pixels de l'image d'origine, ou None si personne n'est détecté."""
        blob, scale, px, py = self._letterbox(bgr)
        out = self._session.run(None, {self._input: blob})[0][0].astype(np.float32)
        if out.shape[0] == _FEATURES:
            out = out.T
        if out.shape[1] != _FEATURES:
            raise RuntimeError(f"Sortie du modèle inattendue {out.shape} : un modèle YOLOv8-pose 17 points est requis.")
        cand = out[out[:, 4] >= self.conf]
        if len(cand) == 0:
            return None
        kp = cand[np.argmax(cand[:, 4]), 5:].reshape(17, 3).copy()
        kp[:, 0] = (kp[:, 0] - px) / scale
        kp[:, 1] = (kp[:, 1] - py) / scale
        return kp
