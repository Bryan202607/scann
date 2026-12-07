import logging
import os

import pytest

from nexusstep import __version__
from nexusstep.app import MODEL_NOTE, main, prepare_user_dir, resource_path, setup_logging, user_data_dir


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"NexusStep {__version__}"


def test_first_launch_creates_user_data_without_overwriting(tmp_path):
    directory = tmp_path / "NexusStep"
    config = prepare_user_dir(directory)
    assert config.read_text(encoding="utf-8") == resource_path("config.example.yaml").read_text(encoding="utf-8")
    assert (directory / "models" / "LISEZMOI.txt").read_text(encoding="utf-8") == MODEL_NOTE and "AGPL" in MODEL_NOTE
    config.write_text("mode: individual\n# modifié par l'utilisateur\n", encoding="utf-8")
    prepare_user_dir(directory)  # un second lancement ne touche pas à la configuration
    assert "modifié par l'utilisateur" in config.read_text(encoding="utf-8")


def test_user_data_dir_uses_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert user_data_dir() == tmp_path / "NexusStep"


def test_log_file_records_errors(tmp_path):
    path = setup_logging(tmp_path)
    setup_logging(tmp_path)  # idempotent : pas de ligne en double
    logging.getLogger("nexusstep").error("essai de journal")
    for h in logging.getLogger().handlers:
        h.flush()
    assert path.read_text(encoding="utf-8").count("essai de journal") == 1


@pytest.mark.skipif(os.environ.get("NEXUSSTEP_SKIP_SELFTEST") == "1", reason="diagnostic complet désactivé")
def test_selftest_passes_and_writes_report(tmp_path):
    report = tmp_path / "rapport.txt"
    assert main(["--selftest", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "DIAGNOSTIC RÉUSSI" in text and "OK  chaîne complète" in text and "KO" not in text
