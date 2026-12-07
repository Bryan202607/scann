"""Point d'entrée de l'application : python -m nexusstep ou NexusStep.exe [--config config.yaml]."""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__
from .admin import LocalAdmin, RemoteAdmin
from .backends import LocalStore, RemoteStore
from .config import Config, load_config
from .net import pki
from .net.wire import Client
from .orchestrator import build_individual, orchestrator_from_store
from .security.rbac import Role
from .security.vault import SecureDB
from .testmode import build_test_orchestrator
from .ui.context import AppContext

OFFICIAL_ROLES = (Role.FOUNDER, Role.COFOUNDER)
MODEL_NOTE = """Modèle de détection des poses (non fourni avec l'application)

NexusStep attend ici le fichier  yolov8n-pose.onnx  (YOLOv8-pose, 17 points, entrée 640x640).
Export :  pip install ultralytics  puis  yolo export model=yolov8n-pose.pt format=onnx imgsz=640

ATTENTION licence : les modèles et l'outil Ultralytics YOLOv8 sont sous licence AGPL-3.0 (licence commerciale
payante sinon). Vérifier que cette licence convient à votre usage avant de déployer, ou choisir un autre
modèle de pose 17 points au format ONNX (même sortie) et renseigner son chemin dans config.yaml (pose_model).
"""


# ---------- installation : données de l'utilisateur, journal de bogues ----------
def user_data_dir() -> Path:
    """Dossier des données modifiables (config, base, calibration, modèle, journal) : %APPDATA%\\NexusStep sous Windows.
    L'application installée (Program Files) reste en lecture seule et se met à jour sans toucher aux données."""
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "NexusStep"


def resource_path(name: str) -> Path:
    """Fichier livré avec l'application (code source ou exécutable PyInstaller)."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / name


def prepare_user_dir(directory: Path) -> Path:
    """Crée le dossier de données au premier lancement (config.yaml copiée de l'exemple) sans jamais écraser l'existant."""
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "config.yaml"
    if not config.exists():
        shutil.copy(resource_path("config.example.yaml"), config)
    models = directory / "models"
    models.mkdir(exist_ok=True)
    note = models / "LISEZMOI.txt"
    if not note.exists():
        note.write_text(MODEL_NOTE, encoding="utf-8")
    return config


def setup_logging(directory: Path) -> Path:
    """Journal nexusstep.log (3 x 1 Mio) : une application sans console doit laisser une trace de ses erreurs."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "nexusstep.log"
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, "_nexusstep", False)]:
        root.removeHandler(h)
        h.close()
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler._nexusstep = True
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    def crash(exc_type, exc, tb) -> None:
        logging.getLogger("nexusstep").critical("Erreur non gérée", exc_info=(exc_type, exc, tb))

    sys.excepthook = crash
    return path


# ---------- diagnostic ----------
def selftest(report: Path | None = None) -> int:
    """Vérifie qu'une installation fonctionne : bibliothèques, base sécurisée, chaîne complète en simulation.
    Code de sortie 0 si tout est bon ; le détail est écrit dans `report` (une application sans console n'affiche rien)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    lines: list[str] = []
    ok = True

    def check(name: str, fn) -> None:
        nonlocal ok
        try:
            lines.append(f"OK  {name} : {fn()}")
        except Exception as exc:
            ok = False
            lines.append(f"KO  {name} : {type(exc).__name__}: {exc}")

    def libraries() -> str:
        import cryptography
        import cv2
        import numpy
        import onnxruntime
        import yaml
        from PySide6 import __version__ as qt
        return (f"numpy {numpy.__version__}, opencv {cv2.__version__}, onnxruntime {onnxruntime.__version__} "
                f"{onnxruntime.get_available_providers()}, cryptography {cryptography.__version__}, PySide6 {qt}, PyYAML {yaml.__version__}")

    def database() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            db = SecureDB.initialize(Path(tmp) / "t.db")
            session = db.login("admin", "admin")
            db.change_own_password(session, "admin", "Diagnostic#2026")
            return f"base chiffrée créée, rotation des clés, intégrité {'OK' if not db.verify_integrity(True) else 'KO'}"

    def interface() -> str:
        from PySide6.QtWidgets import QApplication
        from .ui import theme
        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(theme.STYLE)
        return f"Qt {app.platformName()}"

    def chain() -> str:
        orch = build_test_orchestrator(1)
        orch.prepare()
        res = orch.run_once()
        if res is None or not res.green:
            raise RuntimeError("la personne simulée connue n'a pas été reconnue")
        return f"marche simulée -> brindille -> mesures -> décision VERT ({res.decision.user_id})"

    check("bibliothèques", libraries)
    check("base sécurisée", database)
    check("interface", interface)
    check("chaîne complète", chain)
    text = f"NexusStep {__version__}\n" + "\n".join(lines) + f"\n{'DIAGNOSTIC RÉUSSI' if ok else 'DIAGNOSTIC EN ÉCHEC'}\n"
    if report:
        report.write_text(text, encoding="utf-8")
    if sys.stdout is not None:
        print(text)
    return 0 if ok else 1


# ---------- ouverture de session ----------
def open_database(cfg: Config) -> SecureDB:
    """Mode Individuel : crée la base (compte initial admin / admin) au premier lancement."""
    return SecureDB.initialize(cfg.database) if not cfg.database.exists() else SecureDB(cfg.database)


def open_context(cfg: Config, db: SecureDB | None, username: str, password: str) -> AppContext:
    """Authentifie l'utilisateur et fournit à l'interface ce qu'il a le droit de faire. Lève une SecurityError sinon."""
    if cfg.mode == "individual":
        session = db.login(username, password)
        store = LocalStore(db, session)
        return AppContext(__version__, "INDIVIDUEL", username, session.role, session.must_change,
                          lambda old, new: db.change_own_password(session, old, new),
                          (lambda: build_individual(cfg, store)) if session.role in OFFICIAL_ROLES else None,
                          build_test_orchestrator, LocalAdmin(db, session) if session.role in OFFICIAL_ROLES else None)
    tls = pki.client_context(cfg.group.certs)
    remote = RemoteStore.login(Client(cfg.group.db_host, cfg.group.db_port, tls, "M1 base de données"), username, password)
    role = Role(remote.role)
    return AppContext(__version__, "GROUPÉ", username, role, remote.must_change, remote.change_password,
                      (lambda: orchestrator_from_store(tls, remote)) if role in OFFICIAL_ROLES else None,
                      build_test_orchestrator, RemoteAdmin(remote.client, remote.token) if role in OFFICIAL_ROLES else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="NexusStep")
    ap.add_argument("--config", help="config.yaml (défaut : dossier de données de l'utilisateur)")
    ap.add_argument("--version", action="store_true", help="affiche la version")
    ap.add_argument("--selftest", nargs="?", const="", metavar="RAPPORT", help="diagnostic de l'installation")
    args = ap.parse_args(argv)
    if args.version:
        print(f"NexusStep {__version__}")
        return 0
    if args.selftest is not None:
        return selftest(Path(args.selftest) if args.selftest else None)

    config_path = Path(args.config) if args.config else prepare_user_dir(user_data_dir())
    setup_logging(config_path.parent)
    logging.getLogger("nexusstep").info("Démarrage NexusStep %s (%s)", __version__, config_path)
    try:
        cfg = load_config(config_path)
    except (OSError, KeyError, ValueError) as exc:
        logging.getLogger("nexusstep").error("Configuration illisible : %s", exc)
        print(f"Configuration illisible ({config_path}) : {exc}", file=sys.stderr)
        return 2

    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
    from .ui.control import ControlWindow
    from .ui.dialogs import ChangePasswordDialog, LoginDialog
    from .ui.theme import STYLE, sans

    app = QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    app.setFont(sans(20))
    first_run = cfg.mode == "individual" and not cfg.database.exists()
    db = open_database(cfg) if cfg.mode == "individual" else None
    if first_run:
        QMessageBox.information(None, "NexusStep", "Base créée. Compte initial : admin / admin.\n"
                                "Le mot de passe devra être changé à la première connexion.")
    login = LoginDialog(lambda u, p: open_context(cfg, db, u, p))
    if login.exec() != QDialog.Accepted:
        return 0
    ctx, password = login.result_value, login.inputs[1].text()
    if ctx.must_change and ChangePasswordDialog(password, ctx.change_password, forced=True).exec() != QDialog.Accepted:
        return 0
    window = ControlWindow(ctx)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
