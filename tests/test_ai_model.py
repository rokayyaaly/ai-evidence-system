"""The AI-model plumbing, tested with a tiny stand-in network.

The stand-in is not trained: its "AI probability" simply rises with image
brightness, which makes the expected results easy to reason about.
"""

import io
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from backend.analyzer import analyze_bytes
from backend.detectors import ai_model


def _brightness_model(path, scale=8.0):
    """input (1,3,H,W) -> average brightness -> logit = scale * mean."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    out = helper.make_tensor_value_info("logit", TensorProto.FLOAT, [1, 1])
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "w", "b"], ["logit"], transB=1),
    ]
    inits = [
        helper.make_tensor("w", TensorProto.FLOAT, [1, 3], [scale / 3] * 3),
        helper.make_tensor("b", TensorProto.FLOAT, [1], [0.0]),
    ]
    graph = helper.make_graph(nodes, "brightness", [inp], [out], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _png(value: int, size=(400, 300)) -> bytes:
    rng = np.random.default_rng(0)
    arr = np.clip(np.full((size[1], size[0], 3), value, np.float32) + rng.normal(0, 4, (size[1], size[0], 3)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def installed_model(tmp_path, monkeypatch):
    path = tmp_path / "ai_detector.onnx"
    _brightness_model(path)
    (tmp_path / "ai_detector.json").write_text(json.dumps({
        "name": "test model", "version": "t1", "threshold": 0.5,
        "metrics": {"accuracy": 0.91}, "dataset": "unit-test set",
    }))
    monkeypatch.setenv("AI_MODEL_PATH", str(path))
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)
    return path


def finding(result, fid):
    return next((f for f in result["findings"] if f["id"] == fid), None)


def test_no_model_means_no_finding():
    r = analyze_bytes(_png(200))
    assert finding(r, "ai_model") is None
    assert ai_model.model_status()["installed"] is False


def test_model_flags_ai_like_image(installed_model):
    r = analyze_bytes(_png(230))  # bright -> high "AI" probability from the stand-in
    f = finding(r, "ai_model")
    assert f is not None and f["suspicion"] > 0.5
    assert "91%" in f["detail"] and "unit-test set" in f["detail"]
    assert r["level"] == "high"
    # the weaker noise+metadata hint is not used when the model has spoken
    assert finding(r, "synthetic_hint") is None


def test_model_clears_real_like_image(installed_model):
    r = analyze_bytes(_png(20))  # dark -> low probability
    f = finding(r, "ai_model")
    assert f is not None and f["suspicion"] == 0


def test_small_images_are_upscaled_to_model_input(installed_model):
    p = ai_model.predict(np.full((60, 90, 3), 230, np.uint8))
    assert p is not None and p > 0.9


def test_model_downloaded_from_url(tmp_path, monkeypatch):
    src = tmp_path / "src.onnx"
    _brightness_model(src)
    cache = tmp_path / "cache"
    monkeypatch.setenv("AI_MODEL_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("AI_MODEL_URL", "https://example.test/ai_detector.onnx")
    monkeypatch.setattr(ai_model.tempfile, "gettempdir", lambda: str(cache))
    fetched = []

    def fake_download(url, dest):
        fetched.append(url)
        if url.endswith(".json"):
            dest.write_text(json.dumps({"threshold": 0.6}))
        else:
            dest.write_bytes(src.read_bytes())

    monkeypatch.setattr(ai_model, "_download", fake_download)
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)

    assert ai_model.model_status()["installed"] is True
    assert ai_model._state["meta"]["threshold"] == 0.6
    assert fetched == ["https://example.test/ai_detector.onnx", "https://example.test/ai_detector.json"]


def test_health_reports_model(client, installed_model):
    body = client.get("/api/health").json()
    assert body["ai_model"]["installed"] is True
    assert body["ai_model"]["test_accuracy"] == 0.91


@pytest.mark.parametrize("accuracy, weight", [(0.93, 0.7), (0.8, 0.5), (0.6, 0.0)])
def test_weak_models_count_less(installed_model, accuracy, weight):
    meta = installed_model.with_suffix(".json")
    data = json.loads(meta.read_text())
    data["metrics"]["accuracy"] = accuracy
    meta.write_text(json.dumps(data))
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)
    f = finding(analyze_bytes(_png(230)), "ai_model")
    assert f["weight"] == weight


def test_field_accuracy_takes_precedence(installed_model):
    meta = installed_model.with_suffix(".json")
    data = json.loads(meta.read_text())
    data["metrics"].update(accuracy=0.98, field_accuracy=0.8, n_field=40)
    meta.write_text(json.dumps(data))
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)
    f = finding(analyze_bytes(_png(230)), "ai_model")
    assert f["weight"] == 0.5
    assert "40 real-world test images" in f["detail"]
