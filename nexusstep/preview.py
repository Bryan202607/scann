"""Aperçus sur données synthétiques : métriques (JSON) et images PNG HD."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from .balance import Balance
from .calibration.geometry import board_points, calibrate_intrinsics, estimate_pose
from .config import BoardConfig
from .pipeline import walk_features
from . import __version__
from .backends import LocalSkeleton, LocalStore, SimulatedCapture
from .net import pki
from .net.cluster import ClusterConfig, Machine
from .net.services import CaptureService, DbService, SkeletonService
from .net.wire import Server
from .orchestrator import Orchestrator, build_group
from .render import render_3d, render_cameras, render_network
from .security.rbac import Role
from .security.crypto import TamperError
from .security.vault import SecureDB
from .signature import Profile, Rules, compare, enrol
from .simulation import SIZE, Body, default_intrinsics, make_rig, scale_rig, simulate_walk, synthetic_board_views
from .skeleton import INDEX

BOARD = BoardConfig(cols=8, rows=5, square_m=0.15)
FPS, DURATION, NOISE_PX = 24, 2.4, 1.0
SCALE_ERROR = 0.97  # défaut simulé : cases de la mire mesurées 3 % trop petites -> toutes les longueurs x0,97
BODIES = {
    "A": Body(),
    "B": Body(thigh=0.48, shank=0.46, hip_half=0.11),
    "C": Body(thigh=0.42, shank=0.47, hip_half=0.10),  # imposteur
}
STATIC = ("thigh_l", "thigh_r", "shank_l", "shank_r", "leg_l", "leg_r", "hip_width")


def true_lengths(body: Body) -> dict[str, float]:
    return {"thigh_l": body.thigh, "thigh_r": body.thigh, "shank_l": body.shank, "shank_r": body.shank,
            "leg_l": body.thigh + body.shank, "leg_r": body.thigh + body.shank, "hip_width": 2 * body.hip_half}


def calibration_metrics(rng: np.random.Generator) -> dict:
    K, dist = default_intrinsics()
    intr = calibrate_intrinsics(synthetic_board_views(BOARD, K, dist, SIZE, 15, 0.1, rng), BOARD, SIZE)
    rig = make_rig()
    obj_world = board_points(BOARD) * np.array([1, -1, 1], np.float32)  # mire à plat, Z haut
    centers = {}
    for cid, cam in rig.cameras.items():
        pts = rig.project(cid, obj_world) + rng.normal(0, 0.3, (len(obj_world), 2))
        pose = estimate_pose(pts.astype(np.float32), BOARD, intr)
        centers[cid] = round(float(np.linalg.norm(pose.center - (-cam.R.T @ cam.t))) * 1000, 1)
    return {"intrinsics_rms_px": round(intr.rms, 3), "fx_error_pct": round(abs(intr.K[0, 0] - K[0, 0]) / K[0, 0] * 100, 2),
            "camera_center_error_mm": centers}


def triangulation_run(rng: np.random.Generator) -> dict:
    rig = make_rig()
    truth, dets = simulate_walk(rig, BODIES["A"], rng, NOISE_PX, FPS, DURATION, randomize=False)
    t0 = time.perf_counter()
    poses = [rig.triangulate(d) for d in dets]
    ms = (time.perf_counter() - t0) * 1000 / len(poses)
    return {"rig": rig, "truth": truth, "est": np.stack([p.points for p in poses]), "dets": dets,
            "ms_per_frame": ms, "views": np.stack([p.views for p in poses])}


def triangulation_metrics(run: dict) -> dict:
    err = np.linalg.norm(run["est"] - run["truth"], axis=2) * 1000
    legs = [INDEX[n] for n in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]
    return {"noise_px": NOISE_PX, "frames": int(err.shape[0]), "missing_joints": int(np.isnan(err).sum()),
            "mean_error_mm": round(float(np.nanmean(err)), 1), "p95_error_mm": round(float(np.nanpercentile(err, 95)), 1),
            "legs_mean_error_mm": round(float(np.nanmean(err[:, legs])), 1),
            "mean_views_per_joint": round(float(run["views"].mean()), 2), "ms_per_frame": round(run["ms_per_frame"], 2)}


def identification_run(rng: np.random.Generator, genuine: int = 12) -> dict:
    """Chaîne complète sur un rig mal échelonné (-3 %) : étalonnage balance -> enrôlement A et B -> décisions."""
    true_rig = make_rig()
    rig = scale_rig(true_rig, SCALE_ERROR)

    def walk(body: Body, balance: Balance | None = None):
        _, dets = simulate_walk(true_rig, body, rng, NOISE_PX, FPS, DURATION)
        return walk_features(rig, dets, FPS, balance)

    subjects = [(true_lengths(BODIES[k]), [walk(BODIES[k]).raw for _ in range(5)]) for k in ("A", "B")]
    balance = Balance.fit(subjects)
    raw_a = walk(BODIES["A"]).raw
    err_before = max(abs(raw_a[n] - true_lengths(BODIES["A"])[n]) for n in STATIC) * 1000
    profiles = {k: enrol(k, [walk(BODIES[k], balance).corrected for _ in range(8)]) for k in ("A", "B")}
    results = {"A": [], "B": [], "C": []}
    for k in results:
        for _ in range(genuine):
            results[k].append(compare(walk(BODIES[k], balance).corrected, list(profiles.values())))
    last = walk(BODIES["A"], balance)
    err_after = max(abs(last.corrected[n] - true_lengths(BODIES["A"])[n]) for n in STATIC) * 1000

    # coût d'une marche : latences et pic mémoire Python
    tracemalloc.start()
    res = walk(BODIES["A"], balance)
    t0 = time.perf_counter()
    dec = compare(res.corrected, list(profiles.values()))
    ms_compare = (time.perf_counter() - t0) * 1000
    peak_mib = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()

    imp = walk(BODIES["C"], balance)
    return {
        "balance": balance, "profiles": profiles, "last": last, "decision_green": dec,
        "decision_red": compare(imp.corrected, list(profiles.values())), "last_impostor": imp,
        "metrics": {
            "scale_error_injected_pct": round((SCALE_ERROR - 1) * 100, 1),
            "max_static_length_error_before_mm": round(err_before, 1),
            "max_static_length_error_after_mm": round(err_after, 1),
            "genuine_accept_rate_A": sum(d.user_id == "A" for d in results["A"]) / genuine,
            "genuine_accept_rate_B": sum(d.user_id == "B" for d in results["B"]) / genuine,
            "impostor_reject_rate_C": sum(not d.green for d in results["C"]) / genuine,
            "wrong_profile_accepts": sum(d.green and d.user_id != k for k in ("A", "B") for d in results[k]),
            "ms_triangulation_per_walk": round(res.ms_triangulation, 1),
            "ms_measure": round(res.ms_measure, 2),
            "ms_compare": round(ms_compare, 3),
            "peak_python_mem_mib": round(peak_mib, 1),
        },
    }


def timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - t0) * 1000


def security_run(ident: dict, rng: np.random.Generator) -> dict:
    """Base sécurisée avec le vrai coût Argon2id : comptes, rotation initiale, 200 profils, falsification simulée."""
    with tempfile.TemporaryDirectory() as tmp:
        db = SecureDB.initialize(Path(tmp) / "nexusstep.db")
        _, ms_login = timed(lambda: db.login("admin", "admin"))
        founder = db.login("admin", "admin")
        _, ms_first = timed(lambda: db.change_own_password(founder, "admin", "Fondateur#2026"))
        db.create_account(founder, "cofondateur1", "Cofond#2026", Role.COFOUNDER)
        db.create_account(founder, "dev1", "Dev#20266", Role.DEVELOPER)
        co = db.login("cofondateur1", "Cofond#2026")
        for p in ident["profiles"].values():
            db.enrol_profile(co, p)
        db.set_balance(co, ident["balance"])
        db.set_rules(co, Rules())
        db.start_session(co)
        db.log_passage(co, ident["decision_green"])
        db.log_passage(co, ident["decision_red"])
        base = ident["profiles"]["A"]
        _, ms_enrol = timed(lambda: db.enrol_profile(co, Profile("extra-0", base.mean, base.std)))
        for i in range(1, 200):
            db.enrol_profile(co, Profile(f"extra-{i}", {k: v * (1 + rng.normal(0, 0.05)) for k, v in base.mean.items()}, base.std))
        problems, ms_verify = timed(lambda: db.verify_integrity())
        deep, ms_deep = timed(lambda: db.verify_integrity(deep=True))
        loaded, ms_load = timed(lambda: db.load_profiles(co))
        conn = sqlite3.connect(db.path)  # attaquant : le Développeur devient Fondateur directement dans la base
        conn.execute("UPDATE accounts SET role='fondateur' WHERE username='dev1'")
        conn.commit()
        conn.close()
        tampered = db.verify_integrity(deep=True)
        try:
            db.load_profiles(co)
            blocked = False
        except TamperError:
            blocked = True  # l'opération est refusée et la tentative inscrite au journal
        return {"profiles": len(loaded), "ms_login_founder": round(ms_login, 1), "ms_first_password_change_with_key_rotation": round(ms_first, 1),
                "ms_enrol_profile": round(ms_enrol, 1), "ms_verify_integrity": round(ms_verify, 1), "ms_verify_deep": round(ms_deep, 1),
                "ms_load_profiles": round(ms_load, 1), "intact_problems": len(problems) + len(deep),
                "tamper_role_escalation_detected": bool(tampered), "tamper_blocks_operations": blocked,
                "tamper_message": tampered[0] if tampered else ""}


def network_run(ident: dict, out: Path) -> dict:
    """Mode Groupé réel (TLS mutuel sur 127.0.0.1) puis mode Individuel : durée de chaque étape, puis panne de la machine 3."""
    runs = 5
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pki.create_ca(root / "ca")
        for role in pki.ROLES:
            pki.issue_node(root / "ca", root / role, role, "127.0.0.1")
        true_rig = make_rig()
        rig = scale_rig(true_rig, SCALE_ERROR)  # même étalonnage (faussé de 3 %) que lors de l'enrôlement
        db = SecureDB.initialize(root / "nexusstep.db")
        founder = db.login("admin", "admin")
        db.change_own_password(founder, "admin", "Fondateur#2026")
        db.set_balance(founder, ident["balance"])
        for p in ident["profiles"].values():
            db.enrol_profile(founder, p)
        capture = SimulatedCapture(true_rig, BODIES["A"], np.random.default_rng(3))
        servers = {"db": Server("127.0.0.1", 0, pki.server_context(root / "db"), DbService(db).handlers(), {"orchestrator"}),
                   "fusion": Server("127.0.0.1", 0, pki.server_context(root / "fusion"), CaptureService(capture).handlers(), {"orchestrator"}),
                   "skeleton": Server("127.0.0.1", 0, pki.server_context(root / "skeleton"), SkeletonService(LocalSkeleton(rig)).handlers(), {"orchestrator"})}
        for sv in servers.values():
            sv.start()
        cluster = ClusterConfig({**{r: Machine("127.0.0.1", sv.port) for r, sv in servers.items()},
                                 "orchestrator": Machine("127.0.0.1", 7004)})
        db.set_cluster(founder, cluster)
        db.start_session(founder)
        group = build_group(root / "orchestrator", "127.0.0.1", servers["db"].port, "admin", "Fondateur#2026")
        group.prepare()
        alone = Orchestrator(LocalStore(db, founder), SimulatedCapture(true_rig, BODIES["A"], np.random.default_rng(3)), LocalSkeleton(rig))
        alone.prepare()
        mean = lambda rs: {k: float(np.mean([r.ms[k] for r in rs])) for k in rs[0].ms}
        g_runs = [group.run_once() for _ in range(runs)]
        a_runs = [alone.run_once() for _ in range(runs)]
        g_ms, a_ms = mean(g_runs), mean(a_runs)
        _, rtt = timed(lambda: group.store.get_rules())
        links = {"db": (True, g_ms["log"]), "fusion": (True, g_ms["capture"]), "skeleton": (True, g_ms["skeleton"]), "orchestrator": (True, None)}
        render_network(out / "reseau_groupe.png", cluster, links, g_ms, a_ms, g_runs[-1].green,
                       f"profil {g_runs[-1].decision.user_id} reconnu", __version__)
        servers["skeleton"].stop()  # panne de la machine 3
        down = group.run_once()
        links["skeleton"] = (False, None)
        render_network(out / "reseau_panne.png", cluster, links, down.ms, {}, down.green, (down.error or "").split(" (")[0], __version__)
        for sv in servers.values():
            sv.stop()
        return {"runs": runs, "all_green_group": all(r.green for r in g_runs), "all_green_individual": all(r.green for r in a_runs),
                "group_total_ms": round(sum(g_ms.values()), 1), "individual_total_ms": round(sum(a_ms.values()), 1),
                "ms_by_stage_group": {k: round(x, 1) for k, x in g_ms.items()},
                "ms_small_rpc_roundtrip": round(rtt, 1), "machine_down_is_red": not down.green,
                "machine_down_error": down.error}


def ui_screenshots(out: Path) -> dict:
    """Captures de la VRAIE interface PySide6 (rendu hors écran) : connexion, passage reconnu, passage refusé."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from .security.rbac import Role as R
    from .testmode import build_test_orchestrator
    from .ui import theme
    from .ui.context import AppContext
    from .ui.control import ControlWindow
    from .ui.dialogs import LoginDialog

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.STYLE)
    app.setFont(theme.sans(20))
    login = LoginDialog(lambda u, p: None)
    login.show()
    login.grab().save(str(out / "ui_connexion.png"))
    login.close()
    ctx = AppContext(__version__, "INDIVIDUEL", "admin", R.FOUNDER, False, lambda o, n: None, None, lambda: build_test_orchestrator(5))
    win = ControlWindow(ctx, pause=0.1)
    win.resize(1920, 1080)
    win.show()
    win.btn_test.click()
    names = iter(["ui_controle_vert.png", "ui_controle_rouge.png"])
    shots = []

    def grab(_):
        if len(shots) < 2:
            app.processEvents()
            win.grab().save(str(out / next(names)))
            shots.append(win.last_result.green)

    win.worker.result.connect(grab)
    end = time.time() + 90
    while len(shots) < 2 and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    win.btn_test.click()
    while win.worker.isRunning() and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    win.close()
    return {"screens": 3, "first_green": shots[0] if shots else None, "second_green": shots[1] if len(shots) > 1 else None}


def admin_screenshots(out: Path, ident: dict) -> dict:
    """Captures de la vraie fenêtre d'administration : profils, calibration (+2 cm), comptes, journal sain puis falsifié."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from .admin import LocalAdmin
    from .security.rbac import Role as R
    from .testmode import SandboxStore, build_test_orchestrator
    from .ui import theme
    from .ui.admin import STATIC, AdminWindow
    from .ui.context import AppContext

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.STYLE)
    app.setFont(theme.sans(20))

    def wait(cond, timeout=60.0):
        end = time.time() + timeout
        while not cond() and time.time() < end:
            app.processEvents()
            time.sleep(0.02)

    with tempfile.TemporaryDirectory() as tmp:
        db = SecureDB.initialize(Path(tmp) / "nexusstep.db")
        s = db.login("admin", "admin")
        db.change_own_password(s, "admin", "Fondateur#2026")
        admin = LocalAdmin(db, s)
        admin.create_account("cofondateur1", "Cofond#2026", R.COFOUNDER)
        admin.create_account("dev1", "Dev#20266", R.DEVELOPER)
        for p in ident["profiles"].values():
            admin.enrol_profile(p)
        admin.set_rules(Rules())
        rig, rng = make_rig(), np.random.default_rng(11)
        short = Body(thigh=0.43, shank=0.41, hip_half=0.10)  # la personne mesurée a des os mesurés trop courts de 2 cm
        factory = lambda: Orchestrator(SandboxStore(rig, rng), SimulatedCapture(rig, short, rng), LocalSkeleton(rig))
        ctx = AppContext(__version__, "INDIVIDUEL", "admin", R.FOUNDER, False, lambda o, n: None, factory, build_test_orchestrator, admin)
        win = AdminWindow(ctx, factory)
        win.resize(1500, 900)
        win.show()

        def shot(widget, name):
            win.tabs.setCurrentWidget(widget)
            app.processEvents()
            win.grab().save(str(out / name))

        shot(win.profiles, "ui_admin_profils.png")
        cal = win.calibration
        for name, mm in zip(STATIC, ("450", "450", "430", "430", "880", "880", "200")):
            cal.table.item(STATIC.index(name), 1).setText(mm)
        cal.measure(3)
        wait(lambda: not cal.busy and cal.last_walks)
        cal.add_reference()
        offset_mm = float(cal.table.item(STATIC.index("thigh_l"), 3).text())
        shot(cal, "ui_admin_calibration.png")
        shot(win.accounts, "ui_admin_comptes.png")
        win.audit.verify()
        shot(win.audit, "ui_admin_journal.png")
        conn = sqlite3.connect(db.path)  # attaque directe sur la base : un Développeur devient Fondateur
        conn.execute("UPDATE accounts SET role='fondateur' WHERE username='dev1'")
        conn.commit()
        conn.close()
        win.audit.verify()
        shot(win.audit, "ui_admin_falsification.png")
        win.close()
    return {"screens": 5, "thigh_offset_error_mm": round(abs(offset_mm - 20.0), 1)}


def main(out_dir: str = "previews") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    run = triangulation_run(rng)
    ident = identification_run(rng)
    metrics = {"calibration": calibration_metrics(rng), "triangulation": triangulation_metrics(run),
               "identification": ident["metrics"]}
    metrics["security"] = security_run(ident, rng)
    metrics["network"] = network_run(ident, out)
    metrics["ui"] = ui_screenshots(out)
    metrics["ui_admin"] = admin_screenshots(out, ident)
    f = len(run["est"]) // 2
    render_cameras(run["rig"], run["dets"][f], run["est"][f], out / "brindille_4cams.png")
    render_3d(run["rig"], run["est"], out / "brindille_3d.png", DURATION)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:2]), indent=2))
