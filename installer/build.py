"""Construit l'application : python installer/build.py [--no-check]

Sous Windows : dist/NexusStep/NexusStep.exe, dist/NexusStep-<version>-windows-x64.zip et, si Inno Setup est installé,
dist/NexusStep-Setup-<version>.exe. Le nom de chaque fichier porte la version de nexusstep/__init__.py."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nexusstep import __version__  # noqa: E402

DIST, WORK = ROOT / "dist", ROOT / "build"
WINDOWS = sys.platform == "win32"


def version_info(version: str) -> str:
    """Ressource « Détails » du fichier .exe (clic droit > Propriétés)."""
    nums = (version.split(".") + ["0"] * 4)[:4]
    tup = ", ".join(nums)
    return f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers=({tup}), prodvers=({tup}), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0),
  kids=[
    StringFileInfo([StringTable('040C04B0', [
      StringStruct('CompanyName', 'NexusStep'),
      StringStruct('FileDescription', 'NexusStep - contrôle d\\'accès par analyse 3D de la démarche'),
      StringStruct('FileVersion', '{version}'),
      StringStruct('InternalName', 'NexusStep'),
      StringStruct('OriginalFilename', 'NexusStep.exe'),
      StringStruct('ProductName', 'NexusStep'),
      StringStruct('ProductVersion', '{version}')])]),
    VarFileInfo([VarStruct('Translation', [1036, 1200])])
  ]
)
"""


def build_bundle() -> Path:
    import PyInstaller.__main__ as pyinstaller
    for d in (DIST, WORK):
        shutil.rmtree(d, ignore_errors=True)
    WORK.mkdir(parents=True)
    args = ["--noconfirm", "--clean", "--windowed", "--name", "NexusStep",
            "--distpath", str(DIST), "--workpath", str(WORK / "pyi"), "--specpath", str(WORK),
            "--add-data", f"{ROOT / 'config.example.yaml'}{os.pathsep}.",
            "--add-data", f"{ROOT / 'CHANGELOG.md'}{os.pathsep}.",
            "--collect-submodules", "nexusstep", "--exclude-module", "tkinter"]
    if WINDOWS:
        from installer.make_icon import make_icon
        icon, vfile = WORK / "nexusstep.ico", WORK / "version_info.txt"
        make_icon(icon)
        vfile.write_text(version_info(__version__), encoding="utf-8")
        args += ["--icon", str(icon), "--version-file", str(vfile)]
    pyinstaller.run(args + [str(ROOT / "installer" / "launcher.py")])
    return DIST / "NexusStep"


def make_zip(folder: Path) -> Path:
    tag = "windows" if WINDOWS else sys.platform
    out = DIST / f"NexusStep-{__version__}-{tag}-x64.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, Path(f"NexusStep-{__version__}") / f.relative_to(folder))
    return out


def make_installer() -> Path | None:
    if not WINDOWS:
        return None
    iscc = shutil.which("iscc") or next((p for p in (r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
                                                      r"C:\Program Files\Inno Setup 6\ISCC.exe") if Path(p).exists()), None)
    if not iscc:
        print("Inno Setup introuvable : installeur non généré (le zip reste utilisable).")
        return None
    shutil.copy(WORK / "nexusstep.ico", ROOT / "installer" / "nexusstep.ico")
    subprocess.run([iscc, f"/DAppVersion={__version__}", str(ROOT / "installer" / "installer.iss")], check=True)
    (ROOT / "installer" / "nexusstep.ico").unlink(missing_ok=True)
    return DIST / f"NexusStep-Setup-{__version__}.exe"


def check_bundle(folder: Path) -> None:
    """Lance l'exécutable construit (et non le code source) : il doit réussir son diagnostic complet."""
    exe = folder / ("NexusStep.exe" if WINDOWS else "NexusStep")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "rapport.txt"
        shown = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=120)
        if not WINDOWS and f"NexusStep {__version__}" not in shown.stdout:  # un exe Windows sans console n'affiche rien
            raise SystemExit(f"--version inattendu : {shown.stdout!r} {shown.stderr!r}")
        done = subprocess.run([str(exe), "--selftest", str(report)], timeout=600)
        text = report.read_text(encoding="utf-8") if report.exists() else "(aucun rapport)"
        print(text)
        if done.returncode != 0:
            raise SystemExit("Diagnostic de l'exécutable en échec.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true", help="ne pas lancer le diagnostic de l'exécutable construit")
    args = ap.parse_args()
    print(f"NexusStep {__version__} ({platform.system()})")
    folder = build_bundle()
    if not args.no_check:
        check_bundle(folder)
    for artefact in (make_zip(folder), make_installer()):
        if artefact:
            print("->", artefact)


if __name__ == "__main__":
    main()
