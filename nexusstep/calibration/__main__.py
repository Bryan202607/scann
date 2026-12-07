from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..capture import CaptureError, MultiCapture
from ..config import Config, load_config
from .geometry import CalibrationError, calibrate_intrinsics, check_frame_size, estimate_pose, find_corners
from .store import CalibrationStore

MIN_MOVE_PX = 40.0  # déplacement moyen minimal de la mire entre deux vues retenues


def cmd_intrinsics(cfg: Config, cam_id: str, n_views: int) -> None:
    cam = cfg.camera(cam_id)
    views: list[np.ndarray] = []
    last = None
    size = None
    with MultiCapture([cam], cfg.max_skew_ms) as cap:
        while len(views) < n_views:
            frame = cap.read_synced(timeout=5.0).frames[cam_id]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = (gray.shape[1], gray.shape[0])
            corners = find_corners(gray, cfg.board)
            vis = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(vis, (cfg.board.cols, cfg.board.rows), corners.reshape(-1, 1, 2), True)
                if last is None or float(np.mean(np.linalg.norm(corners - last, axis=1))) > MIN_MOVE_PX:
                    views.append(corners)
                    last = corners
            cv2.putText(vis, f"{cam_id}: {len(views)}/{n_views} (q pour terminer)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("NexusStep - intrinsèques", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cv2.destroyAllWindows()
    intr = calibrate_intrinsics(views, cfg.board, size)
    CalibrationStore(cfg.calibration_dir).save_intrinsics(cam_id, intr)
    print(f"{cam_id}: {len(views)} vues, erreur de reprojection {intr.rms:.3f}px, fx={intr.K[0, 0]:.1f}")


def cmd_extrinsics(cfg: Config, n_sets: int, max_attempts: int = 300) -> None:
    store = CalibrationStore(cfg.calibration_dir)
    intr = {c.id: store.load_intrinsics(c.id) for c in cfg.cameras}
    acc: dict[str, list[np.ndarray]] = {c.id: [] for c in cfg.cameras}
    missed: dict[str, int] = {c.id: 0 for c in cfg.cameras}
    attempts = 0
    with MultiCapture(cfg.cameras, cfg.max_skew_ms) as cap:
        while len(acc[cfg.cameras[0].id]) < n_sets:
            if attempts >= max_attempts:
                worst = max(missed, key=missed.get)
                raise SystemExit(f"Mire non détectée par toutes les caméras (souvent: {worst}). "
                                 "Poser la mire à plat, visible des 4 caméras.")
            attempts += 1
            sf = cap.read_synced(timeout=5.0)
            found = {}
            for cid, frame in sf.frames.items():
                check_frame_size(frame.shape, intr[cid], cid)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners = find_corners(gray, cfg.board)
                if corners is None:
                    missed[cid] += 1
                else:
                    found[cid] = corners
            if len(found) == len(cfg.cameras):
                for cid, c in found.items():
                    acc[cid].append(c)
    for cam in cfg.cameras:
        mean_corners = np.mean(np.stack(acc[cam.id]), axis=0)  # mire immobile : on moyenne le bruit
        pose = estimate_pose(mean_corners, cfg.board, intr[cam.id])
        store.save_pose(cam.id, pose)
        x, y, z = pose.center
        print(f"{cam.id}: position monde ({x:+.3f}, {y:+.3f}, {z:+.3f}) m, reprojection {pose.reproj_px:.3f}px")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m nexusstep.calibration")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_i = sub.add_parser("intrinsics", help="calibre une caméra (mire déplacée devant elle)")
    p_i.add_argument("camera")
    p_i.add_argument("--views", type=int, default=25)
    p_e = sub.add_parser("extrinsics", help="positionne les caméras (mire à plat au sol, vue par toutes)")
    p_e.add_argument("--sets", type=int, default=15)
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
        if args.cmd == "intrinsics":
            cmd_intrinsics(cfg, args.camera, args.views)
        else:
            cmd_extrinsics(cfg, args.sets)
    except (CalibrationError, CaptureError, FileNotFoundError, KeyError) as exc:
        raise SystemExit(f"Erreur : {exc}")


if __name__ == "__main__":
    main()
