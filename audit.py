"""Audit automatique : python audit.py (code de sortie 0 si tout est conforme)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
FORBIDDEN = {
    r"\b(TODO|FIXME|XXX)\b": "placeholder laissé dans le code",
    r"(?<![.\w])(eval|exec)\(": "exécution dynamique de code",  # app.exec() de Qt est une méthode : non concerné
    r"\bpickle\b": "désérialisation non sûre",
    r"shell\s*=\s*True": "commande shell",
    r"\bos\.system\(": "commande shell",
    r"yaml\.load\(": "yaml non sûr (utiliser safe_load)",
    r"verify\s*=\s*False": "TLS non vérifié",
    r"hashlib\.(md5|sha1)|\bARC4\b|\bTripleDES\b|\bBlowfish\b": "algorithme cryptographique faible",
    r"(?<!\w)random\.(random|randint|choice)\(": "aléa non cryptographique (utiliser os.urandom)",
}
LIMITS = {  # seuils sur les métriques synthétiques
    ("calibration", "intrinsics_rms_px"): 0.3,
    ("calibration", "fx_error_pct"): 1.0,
    ("triangulation", "mean_error_mm"): 15.0,
    ("triangulation", "legs_mean_error_mm"): 15.0,
    ("triangulation", "missing_joints"): 0,
    ("triangulation", "ms_per_frame"): 20.0,
    ("identification", "max_static_length_error_after_mm"): 4.0,
    ("identification", "wrong_profile_accepts"): 0,
    ("identification", "ms_triangulation_per_walk"): 600.0,
    ("identification", "ms_measure"): 20.0,
    ("identification", "ms_compare"): 5.0,
    ("identification", "peak_python_mem_mib"): 200.0,
    ("security", "intact_problems"): 0,
    ("security", "ms_login_founder"): 1500.0,
    ("security", "ms_verify_integrity"): 250.0,
    ("security", "ms_load_profiles"): 400.0,
    ("ui_admin", "thigh_offset_error_mm"): 3.0,
    ("network", "group_total_ms"): 1500.0,
    ("network", "ms_small_rpc_roundtrip"): 150.0,
}
MINIMUMS = {  # taux minimaux
    ("identification", "genuine_accept_rate_A"): 0.9,
    ("identification", "genuine_accept_rate_B"): 0.9,
    ("identification", "impostor_reject_rate_C"): 1.0,
    ("security", "tamper_role_escalation_detected"): 1,
    ("security", "tamper_blocks_operations"): 1,
    ("network", "all_green_group"): 1,
    ("network", "all_green_individual"): 1,
    ("network", "machine_down_is_red"): 1,
    ("ui", "screens"): 3,
    ("ui_admin", "screens"): 5,
}
CENTER_LIMIT_MM = 40.0


def run(*cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    failures: list[str] = []

    r = run("pyflakes", "nexusstep", "tests", "tools", "installer", "audit.py")
    print(f"[{'OK' if r.returncode == 0 else 'KO'}] pyflakes (imports inutiles, noms indéfinis)")
    if r.returncode:
        failures.append("pyflakes:\n" + r.stdout + r.stderr)

    bad = []
    for f in sorted((ROOT / "nexusstep").rglob("*.py")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for pat, why in FORBIDDEN.items():
                if re.search(pat, line):
                    bad.append(f"{f.relative_to(ROOT)}:{n}: {why}")
    print(f"[{'OK' if not bad else 'KO'}] motifs interdits (placeholders, exec dynamique, shell, TLS)")
    failures += bad

    sys.path.insert(0, str(ROOT))
    from nexusstep import __version__
    from tools.release import changelog_version
    same = __version__ == changelog_version()
    print(f"[{'OK' if same else 'KO'}] version {__version__} = dernière entrée du CHANGELOG ({changelog_version()})")
    if not same:
        failures.append("la version du code et celle du CHANGELOG diffèrent : utiliser tools/release.py")

    r = run("pytest", "-q")
    print(f"[{'OK' if r.returncode == 0 else 'KO'}] pytest : {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()}")
    if r.returncode:
        failures.append("pytest:\n" + r.stdout[-2000:])

    r = run("nexusstep.preview", "previews")
    if r.returncode:
        failures.append("preview:\n" + r.stderr[-2000:])
        print("[KO] aperçus synthétiques")
    else:
        m = json.loads((ROOT / "previews" / "metrics.json").read_text(encoding="utf-8"))
        problems = [f"{a}.{b} = {m[a][b]} (limite {lim})" for (a, b), lim in LIMITS.items() if m[a][b] > lim]
        problems += [f"{a}.{b} = {m[a][b]} (minimum {lim})" for (a, b), lim in MINIMUMS.items() if m[a][b] < lim]
        problems += [f"calibration.{c} = {e} mm (limite {CENTER_LIMIT_MM})"
                     for c, e in m["calibration"]["camera_center_error_mm"].items() if e > CENTER_LIMIT_MM]
        print(f"[{'OK' if not problems else 'KO'}] métriques synthétiques")
        print(json.dumps(m, indent=2))
        failures += problems

    print("\nRESULTAT :", "CONFORME" if not failures else f"{len(failures)} problème(s)")
    for f in failures:
        print(" -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
