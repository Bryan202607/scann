"""Lance une machine du cluster : python -m nexusstep.net.node <db|fusion|skeleton> --certs <dossier> ..."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import pki
from .services import CaptureService, DbService, SkeletonService
from .wire import Server


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m nexusstep.net.node")
    ap.add_argument("role", choices=["db", "fusion", "skeleton"])
    ap.add_argument("--certs", required=True, type=Path, help="dossier avec node.crt, node.key, ca.crt de cette machine")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--db", type=Path, help="role db : fichier de la base")
    ap.add_argument("--calibration", type=Path, help="role skeleton : dossier de calibration")
    ap.add_argument("--cameras", help="role skeleton : identifiants des caméras, séparés par des virgules")
    ap.add_argument("--config", type=Path, help="role fusion : config.yaml (caméras, modèle de pose, calibration)")
    ap.add_argument("--simulate", action="store_true", help="role fusion : marche simulée au lieu des caméras")
    a = ap.parse_args()

    if a.role == "db":
        from ..security.vault import SecureDB
        handlers = DbService(SecureDB(a.db)).handlers()
    elif a.role == "skeleton":
        from ..calibration.store import CalibrationStore
        from ..backends import LocalSkeleton
        from ..fusion3d import Rig
        rig = Rig.from_store(CalibrationStore(a.calibration), a.cameras.split(","))
        handlers = SkeletonService(LocalSkeleton(rig)).handlers()
    elif a.simulate:
        import numpy as np
        from ..backends import SimulatedCapture
        from ..simulation import Body, make_rig
        handlers = CaptureService(SimulatedCapture(make_rig(), Body(), np.random.default_rng())).handlers()
    else:
        from ..calibration.store import CalibrationStore
        from ..config import load_config
        from ..fusion3d import Rig
        from ..orchestrator import live_capture
        cfg = load_config(a.config)
        rig = Rig.from_store(CalibrationStore(cfg.calibration_dir), [c.id for c in cfg.cameras])
        handlers = CaptureService(live_capture(cfg, rig)).handlers()

    server = Server(a.host, a.port, pki.server_context(a.certs), handlers, {"orchestrator"}).start()
    print(f"{a.role} à l'écoute sur {a.host}:{server.port} (TLS 1.3, certificat client obligatoire)")
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
