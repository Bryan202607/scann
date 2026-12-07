"""Services des machines 1 à 3 : exposent les interfaces de backends.py sur le réseau."""
from __future__ import annotations

import secrets
import threading

from ..backends import (CaptureBackend, LocalSkeleton, LocalStore, SkeletonBackend, decision_from_dict,
                        detections_from_json, detections_to_json, points_to_json, profile_to_dict)
from ..admin import LocalAdmin, dispatch
from ..security.vault import SecureDB, Session


class DbService:
    """Machine 1. Les clés restent ici : les autres machines ne reçoivent que les données utiles à un passage,
    après ouverture d'une session par un compte autorisé (Fondateur ou Co-fondateur)."""

    def __init__(self, db: SecureDB) -> None:
        self.db = db
        self._lock = threading.Lock()  # une seule connexion SQLite, accès sérialisé
        self._sessions: dict[str, Session] = {}

    def handlers(self) -> dict:
        return {"login": self._login, "logout": self._logout,
                "load_profiles": lambda a, p: self._with_store(a, lambda s: [profile_to_dict(x) for x in s.load_profiles()]),
                "get_balance": lambda a, p: self._with_store(a, self._balance),
                "get_rules": lambda a, p: self._with_store(a, lambda s: {"k": s.get_rules().k}),
                "get_cluster": lambda a, p: self._with_store(a, lambda s: (c.to_dict() if (c := s.get_cluster()) else None)),
                "log_passage": self._log_passage,
                "admin": self._admin,
                "change_password": lambda a, p: self._with_session(a, lambda db, ses: db.change_own_password(ses, a["old"], a["new"])),
                "start_session": lambda a, p: self._with_session(a, lambda db, ses: db.start_session(ses)),
                "stop_session": lambda a, p: self._with_session(a, lambda db, ses: db.stop_session(ses))}

    @staticmethod
    def _balance(store: LocalStore):
        b = store.get_balance()
        return {"gain": b.gain, "offset": b.offset} if b else None

    def _login(self, args: dict, peer: str) -> dict:
        with self._lock:
            session = self.db.login(args["username"], args["password"])
            token = secrets.token_hex(16)
            self._sessions[token] = session
        return {"token": token, "role": session.role.value, "must_change": session.must_change}

    def _logout(self, args: dict, peer: str) -> bool:
        with self._lock:
            return self._sessions.pop(args.get("token"), None) is not None

    def _with_store(self, args: dict, fn):
        with self._lock:
            session = self._sessions.get(args.get("token"))
            if session is None:
                raise PermissionError("Session inconnue ou expirée.")
            return fn(LocalStore(self.db, session))

    def _admin(self, args: dict, peer: str):
        return self._with_session(args, lambda db, ses: dispatch(LocalAdmin(db, ses), args["method"], args.get("args", {})))

    def _with_session(self, args: dict, fn):
        with self._lock:
            session = self._sessions.get(args.get("token"))
            if session is None:
                raise PermissionError("Session inconnue ou expirée.")
            return fn(self.db, session)

    def _log_passage(self, args: dict, peer: str):
        return self._with_store(args, lambda s: s.log_passage(decision_from_dict(args["decision"]), args.get("note", "")))


class CaptureService:
    """Machine 2 : acquisition des 4 caméras et détection 2D des poses (GPU)."""

    def __init__(self, capture: CaptureBackend) -> None:
        self.capture = capture

    def handlers(self) -> dict:
        return {"detect_walk": self._detect}

    def _detect(self, args: dict, peer: str) -> dict:
        dets, fps = self.capture.detect_walk()
        return {"frames": detections_to_json(dets), "fps": fps}


class SkeletonService:
    """Machine 3 : triangulation et génération de la brindille 3D."""

    def __init__(self, skeleton: SkeletonBackend | LocalSkeleton) -> None:
        self.skeleton = skeleton

    def handlers(self) -> dict:
        return {"reconstruct": self._reconstruct}

    def _reconstruct(self, args: dict, peer: str) -> list:
        points = self.skeleton.reconstruct(detections_from_json(args["frames"]), float(args["fps"]))
        return points_to_json(points)
