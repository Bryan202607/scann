import pytest

from nexusstep import __version__
from tools.release import apply, bump, changelog_version, current_version, parse


def test_bump_schema():
    assert bump("0.7.1", "patch") == "0.7.2"
    assert bump("0.7.2", "brick") == "0.8.0"
    assert bump("0.9.4", "major") == "1.0.0"
    with pytest.raises(ValueError):
        bump("0.7.1", "inconnu")
    with pytest.raises(ValueError):
        parse("0.7")


def test_apply_updates_version_and_changelog(tmp_path):
    version = tmp_path / "__init__.py"
    changelog = tmp_path / "CHANGELOG.md"
    version.write_text('__version__ = "0.7.1"  # note\n', encoding="utf-8")
    changelog.write_text("# Journal des versions\n\n## 0.7.1 — 2026-01-01\n- avant\n", encoding="utf-8")
    apply("0.7.2", "correction du démarrage", version, changelog, today="2026-02-02")
    assert current_version(version) == "0.7.2" and "# note" in version.read_text(encoding="utf-8")
    assert changelog_version(changelog) == "0.7.2"
    assert changelog.read_text(encoding="utf-8").startswith("# Journal des versions\n\n## 0.7.2 — 2026-02-02\n- correction du démarrage\n\n## 0.7.1")
    with pytest.raises(ValueError, match="supérieure"):
        apply("0.7.2", "doublon", version, changelog)


def test_repository_version_matches_changelog():
    assert __version__ == changelog_version() == current_version()
