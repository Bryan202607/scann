"""Numéros de version : python tools/release.py patch|brick|major|set X.Y.Z -m "message"

Schéma 0.<brique>.<correctif> : `patch` pour une correction ou une mise à jour (0.7.1 -> 0.7.2),
`brick` pour une nouvelle brique fonctionnelle (0.7.2 -> 0.8.0), `major` pour la première version stable (-> 1.0.0)."""
from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE, CHANGELOG = ROOT / "nexusstep" / "__init__.py", ROOT / "CHANGELOG.md"
VERSION_RE = re.compile(r'^__version__ = "(\d+)\.(\d+)\.(\d+)"', re.M)


def parse(version: str) -> tuple[int, int, int]:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
    if not m:
        raise ValueError(f"Version invalide : {version} (attendu X.Y.Z)")
    return int(m[1]), int(m[2]), int(m[3])


def bump(version: str, kind: str) -> str:
    major, minor, patch = parse(version)
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if kind == "brick":
        return f"{major}.{minor + 1}.0"
    if kind == "major":
        return f"{major + 1}.0.0"
    raise ValueError(f"Type de version inconnu : {kind}")


def current_version(path: Path = VERSION_FILE) -> str:
    m = VERSION_RE.search(path.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"__version__ introuvable dans {path}")
    return ".".join(m.groups())


def changelog_version(path: Path = CHANGELOG) -> str:
    m = re.search(r"^## (\d+\.\d+\.\d+)", path.read_text(encoding="utf-8"), re.M)
    if not m:
        raise ValueError("Aucune version dans CHANGELOG.md")
    return m[1]


def apply(new: str, message: str, version_file: Path = VERSION_FILE, changelog: Path = CHANGELOG, today: str | None = None) -> None:
    parse(new)
    old = current_version(version_file)
    if parse(new) <= parse(old):
        raise ValueError(f"La nouvelle version {new} doit être supérieure à {old}.")
    text = version_file.read_text(encoding="utf-8")
    version_file.write_text(VERSION_RE.sub(f'__version__ = "{new}"', text, count=1), encoding="utf-8")
    entry = f"## {new} — {today or datetime.date.today().isoformat()}\n- {message}\n\n"
    body = changelog.read_text(encoding="utf-8")
    head, _, rest = body.partition("\n\n")
    changelog.write_text(f"{head}\n\n{entry}{rest}", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["patch", "brick", "major", "set"])
    ap.add_argument("version", nargs="?", help="avec « set » : la version exacte")
    ap.add_argument("-m", "--message", required=True, help="ce qui change dans cette version")
    a = ap.parse_args()
    new = a.version if a.kind == "set" else bump(current_version(), a.kind)
    apply(new, a.message)
    print(f"Version {new}. Pour publier :")
    print(f'  git add -A && git commit -m "NexusStep {new}" && git tag v{new} && git push && git push --tags')
    print("  (le tag déclenche la construction Windows sur GitHub : zip et installeur nommés avec la version)")


if __name__ == "__main__":
    main()
