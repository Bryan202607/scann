import pytest

from nexusstep.config import BoardConfig, load_config

YAML = """
cameras:
  - {id: a, source: 0}
  - {id: b, source: "rtsp://10.0.0.2/s"}
board: {cols: 8, rows: 5, square_m: 0.1}
calibration_dir: cal
pose_model: m/pose.onnx
pose_conf: 0.5
"""


def test_load(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(YAML, encoding="utf-8")
    cfg = load_config(p)
    assert [c.id for c in cfg.cameras] == ["a", "b"]
    assert cfg.cameras[0].source == 0
    assert cfg.calibration_dir == tmp_path / "cal"
    assert cfg.pose_model == tmp_path / "m" / "pose.onnx"
    assert cfg.pose_conf == 0.5
    assert cfg.mode == "individual" and cfg.database == tmp_path / "nexusstep.db" and cfg.group is None


def test_duplicate_ids(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(YAML.replace("id: b", "id: a"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_single_camera_rejected(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(YAML.replace('  - {id: b, source: "rtsp://10.0.0.2/s"}\n', ""), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_board_parity():
    with pytest.raises(ValueError):
        BoardConfig(cols=8, rows=6, square_m=0.1)


def test_example_config_loads():
    from pathlib import Path
    cfg = load_config(Path(__file__).parent.parent / "config.example.yaml")
    assert len(cfg.cameras) == 4


def test_group_mode_needs_group_section(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(YAML + "mode: group\n", encoding="utf-8")
    with pytest.raises(ValueError, match="group"):
        load_config(p)
    p.write_text(YAML + "mode: group\ngroup: {certs: pki/o, db_host: 10.0.0.1, db_port: 7001}\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.group.certs == tmp_path / "pki" / "o" and cfg.group.db_port == 7001
    p.write_text(YAML + "mode: autre\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)
