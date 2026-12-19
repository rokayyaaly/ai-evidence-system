"""Splice and synthetic-voice model plumbing, tested with tiny stand-in networks."""

import io
import json

import numpy as np
import onnx
import pytest
import soundfile as sf
from onnx import TensorProto, helper
from PIL import Image

from backend.analyzer import analyze_bytes
from backend.detectors import audio_features as af
from backend.detectors import splice_model, voice_model


def _save(nodes, inits, inp_shape, out_name, out_shape, path):
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, inp_shape)
    out = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)
    model = helper.make_model(helper.make_graph(nodes, "stand-in", [inp], [out], inits),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


@pytest.fixture
def splice_installed(tmp_path, monkeypatch):
    # per-pixel logit = 4 * (sum of normalised channels) - 2: bright pixels look "pasted in"
    path = tmp_path / "splice_detector.onnx"
    _save([helper.make_node("Conv", ["input", "w", "b"], ["mask"])],
          [helper.make_tensor("w", TensorProto.FLOAT, [1, 3, 1, 1], [4.0, 4.0, 4.0]),
           helper.make_tensor("b", TensorProto.FLOAT, [1], [-2.0])],
          [1, 3, 512, 512], "mask", [1, 1, 512, 512], path)
    path.with_suffix(".json").write_text(json.dumps({
        "name": "test splice", "image_threshold": 0.5, "pixel_threshold": 0.5,
        "metrics": {"image_accuracy": 0.9}}))
    monkeypatch.setenv("SPLICE_MODEL_PATH", str(path))
    splice_model.MODEL.reset()
    return path


@pytest.fixture
def voice_installed(tmp_path, monkeypatch):
    # logit = max of the normalised log-mel - 4 (an untrained stand-in)
    path = tmp_path / "voice_detector.onnx"
    _save([helper.make_node("GlobalMaxPool", ["input"], ["pooled"]),
           helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
           helper.make_node("Gemm", ["flat", "w", "b"], ["logit"], transB=1)],
          [helper.make_tensor("w", TensorProto.FLOAT, [1, 1], [1.0]),
           helper.make_tensor("b", TensorProto.FLOAT, [1], [-4.0])],
          [1, 1, af.N_MELS, af.FRAMES], "logit", [1, 1], path)
    path.with_suffix(".json").write_text(json.dumps({
        "name": "test voice", "threshold": 0.5, "metrics": {"accuracy": 0.8}}))
    monkeypatch.setenv("VOICE_MODEL_PATH", str(path))
    voice_model.MODEL.reset()
    return path


def _jpeg(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _find(result, fid):
    return next((f for f in result["findings"] if f["id"] == fid), None)


def test_no_models_no_findings(photo_jpeg, clean_wav):
    assert _find(analyze_bytes(photo_jpeg), "splice_model") is None
    assert _find(analyze_bytes(clean_wav), "voice_model") is None
    assert splice_model.MODEL.status()["installed"] is False


def test_splice_model_marks_region(splice_installed):
    dark = np.full((600, 800, 3), 30, np.uint8)
    patched = dark.copy()
    patched[200:400, 300:500] = 240
    r = analyze_bytes(_jpeg(patched))
    f = _find(r, "splice_model")
    assert f["suspicion"] > 0.9 and f["weight"] == 0.6
    assert "of the image marked" in f["value"]
    assert r["visuals"]["splice_heatmap"].startswith("data:image/jpeg;base64,")
    clean = _find(analyze_bytes(_jpeg(dark)), "splice_model")
    assert clean["suspicion"] == 0.0


def test_splice_mask_matches_image_size(splice_installed):
    rgb = np.zeros((300, 450, 3), np.uint8)
    prob, score = splice_model.predict_mask(rgb)
    assert prob.shape == (300, 450) and 0 <= score <= 1


def _tone_wav(seconds=6, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_voice_model_scores_audio(voice_installed, clean_wav):
    tone = _find(analyze_bytes(_tone_wav()), "voice_model")
    speechish = _find(analyze_bytes(clean_wav), "voice_model")
    assert tone is not None and speechish is not None
    assert tone["weight"] == 0.5                   # accuracy 0.8 -> reduced weight
    p_tone = float(tone["value"].split("%")[0])
    p_other = float(speechish["value"].split("%")[0])
    assert 0 <= p_tone <= 100 and 0 <= p_other <= 100
    assert p_tone != p_other                      # the input actually reaches the network


def test_health_lists_all_models(client, splice_installed, voice_installed):
    body = client.get("/api/health").json()
    assert body["splice_model"]["installed"] is True
    assert body["voice_model"]["installed"] is True
    assert body["ai_model"]["installed"] is False


def test_audio_features():
    sr = 44100
    t = np.arange(sr * 2) / sr
    y = af.resample(np.sin(2 * np.pi * 1000 * t).astype(np.float32), sr)
    assert len(y) == 32000
    peak_hz = np.argmax(np.abs(np.fft.rfft(y))) * af.SAMPLE_RATE / len(y)
    assert abs(peak_hz - 1000) < 2
    feats = af.log_mel(af.fit_clip(y))
    assert feats.shape == (af.N_MELS, af.FRAMES)
    assert abs(feats.mean()) < 1e-3
    assert af.clip_starts(10) == [0]
    assert af.clip_starts(af.CLIP_SAMPLES * 3) == [0, af.CLIP_SAMPLES, af.CLIP_SAMPLES * 2]
    assert len(af.fit_clip(np.ones(100, np.float32))) == af.CLIP_SAMPLES
