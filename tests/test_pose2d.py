import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
import onnxruntime as ort  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from nexusstep.pose2d import PoseDetector  # noqa: E402


def _fake_model(path, detections):
    """Modèle ONNX factice qui renvoie une sortie YOLOv8-pose (1, 56, N) constante."""
    out = np.zeros((1, 56, len(detections)), np.float32)
    for i, (score, kp_xy) in enumerate(detections):
        out[0, :4, i] = (320, 320, 100, 300)
        out[0, 4, i] = score
        for k, (x, y) in enumerate(kp_xy):
            out[0, 5 + 3 * k: 8 + 3 * k, i] = (x, y, 0.9)
    node = helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(out))
    graph = helper.make_graph(
        [node], "fake",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(out.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


KP = [(100 + 10 * k, 200 + 5 * k) for k in range(17)]


def test_best_person_and_letterbox_mapping(tmp_path):
    _fake_model(tmp_path / "m.onnx", [(0.2, [(0, 0)] * 17), (0.9, KP), (0.6, [(1, 1)] * 17)])
    det = PoseDetector(tmp_path / "m.onnx", conf=0.4)
    kp = det.detect(np.zeros((720, 1280, 3), np.uint8))  # échelle 0.5, marge haute 140 px
    assert kp.shape == (17, 3)
    assert np.allclose(kp[:, 0], [(x - 0) / 0.5 for x, _ in KP])
    assert np.allclose(kp[:, 1], [(y - 140) / 0.5 for _, y in KP])


def test_no_detection_below_threshold(tmp_path):
    _fake_model(tmp_path / "m.onnx", [(0.2, KP)])
    assert PoseDetector(tmp_path / "m.onnx", conf=0.4).detect(np.zeros((720, 1280, 3), np.uint8)) is None


def test_gpu_provider_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    _fake_model(tmp_path / "m.onnx", [(0.9, KP)])
    real = ort.InferenceSession

    def flaky(path, opts, providers):
        if providers[0] != "CPUExecutionProvider":
            raise RuntimeError("pilote graphique défaillant ou mémoire vidéo insuffisante")
        return real(path, opts, providers=providers)

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", flaky)
    det = PoseDetector(tmp_path / "m.onnx")  # le GPU échoue à l'ouverture : repli sur le CPU, sans erreur
    assert det.provider == "CPUExecutionProvider"


def test_missing_model():
    with pytest.raises(FileNotFoundError):
        PoseDetector("absent.onnx")
