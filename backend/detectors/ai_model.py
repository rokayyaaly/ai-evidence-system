"""AI-generated image detection with a trained model (ONNX).

The model is trained on Kaggle with training/ai_detector_kaggle.ipynb and
exported to ONNX. It runs on OpenCV's built-in network module (cv2.dnn),
which the project already ships, so the model adds no Python packages to the
Vercel bundle: only the model file itself (about 16 MB for EfficientNet-B0).

Files (next to each other):
    models/ai_detector.onnx   the network
    models/ai_detector.json   its settings: input size, normalisation,
                              threshold and test-set accuracy

Where the model is looked for:
    AI_MODEL_PATH   path to the .onnx file (default: models/ai_detector.onnx)
    AI_MODEL_URL    optional: download the .onnx from here on first use
                    (e.g. a Hugging Face or GitHub release link) when the
                    file is not bundled; the .json is fetched from the same
                    URL with .json in place of .onnx.

If no model is available the detector reports nothing and the rest of the
analysis runs as before.
"""

import json
import logging
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .scoring import Finding, ramp

log = logging.getLogger("evidence")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "models" / "ai_detector.onnx"

_lock = threading.Lock()
_run_lock = threading.Lock()  # a cv2.dnn network must not run two inputs at once
_state: dict = {"loaded": False, "session": None, "meta": None, "error": None}


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "evidence-auth"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def _locate() -> tuple[Path | None, Path | None]:
    path = Path(os.getenv("AI_MODEL_PATH", str(DEFAULT_PATH)))
    if path.exists():
        return path, path.with_suffix(".json")

    url = os.getenv("AI_MODEL_URL", "").strip()
    if not url:
        return None, None
    cache = Path(tempfile.gettempdir()) / "ai_detector"
    cache.mkdir(parents=True, exist_ok=True)
    onnx_path, meta_path = cache / "ai_detector.onnx", cache / "ai_detector.json"
    if not onnx_path.exists():
        log.info("downloading AI model from %s", url)
        _download(url, onnx_path)
    if not meta_path.exists():
        meta_url = url[: -len(".onnx")] + ".json" if url.endswith(".onnx") else ""
        if meta_url:
            try:
                _download(meta_url, meta_path)
            except Exception:  # settings are optional; defaults are used
                log.warning("no model settings at %s", meta_url)
    return onnx_path, meta_path


def _load():
    """Load the model once per process. Returns (session, meta) or (None, None)."""
    if _state["loaded"]:
        return _state["session"], _state["meta"]
    with _lock:
        if _state["loaded"]:
            return _state["session"], _state["meta"]
        try:
            onnx_path, meta_path = _locate()
            if onnx_path is not None:
                session = cv2.dnn.readNetFromONNX(str(onnx_path))
                session.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                session.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                meta = {}
                if meta_path is not None and meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                _state.update(session=session, meta=_with_defaults(meta))
        except Exception as e:
            log.exception("AI model could not be loaded")
            _state["error"] = str(e)
        _state["loaded"] = True
    return _state["session"], _state["meta"]


def _with_defaults(meta: dict) -> dict:
    out = {
        "input_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "output": "logit",  # or "probability"
        "threshold": 0.5,
        "name": "AI image detector",
    }
    out.update(meta or {})
    return out


def model_status() -> dict:
    session, meta = _load()
    if session is None:
        return {"installed": False, "error": _state["error"]}
    return {
        "installed": True,
        "name": meta.get("name"),
        "version": meta.get("version"),
        "test_accuracy": meta.get("metrics", {}).get("accuracy"),
    }


def _crops(rgb: np.ndarray, size: int, count: int) -> np.ndarray:
    """Crops at the image's own resolution (resizing destroys the faint
    traces generators leave), matching how the model was trained."""
    h, w = rgb.shape[:2]
    if min(h, w) < size:
        scale = size / min(h, w)
        img = Image.fromarray(rgb).resize((max(size, round(w * scale)), max(size, round(h * scale))),
                                          Image.BICUBIC)
        rgb = np.asarray(img)
        h, w = rgb.shape[:2]
    cy, cx = (h - size) // 2, (w - size) // 2
    spots = [(cy, cx), (0, 0), (0, w - size), (h - size, 0), (h - size, w - size)]
    return np.stack([rgb[y:y + size, x:x + size] for y, x in spots[:count]])


def predict(rgb: np.ndarray, crops: int = 5) -> float | None:
    """Probability (0-1) that an RGB uint8 image is AI-generated, or None."""
    session, meta = _load()
    if session is None:
        return None
    size = int(meta["input_size"])
    batch = _crops(rgb, size, crops).astype(np.float32) / 255.0
    batch = (batch - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
    batch = np.ascontiguousarray(batch.transpose(0, 3, 1, 2))
    rows = []
    with _run_lock:
        for crop in batch:  # one at a time: the exported model has a fixed batch of 1
            session.setInput(crop[None])
            rows.append(np.asarray(session.forward(), dtype=np.float64).reshape(-1))
    out = np.stack(rows)
    if out.shape[1] == 2:  # two-class softmax head: [real, ai]
        e = np.exp(out - out.max(axis=1, keepdims=True))
        probs = (e / e.sum(axis=1, keepdims=True))[:, 1]
    elif meta["output"] == "probability":
        probs = out[:, 0]
    else:
        probs = 1.0 / (1.0 + np.exp(-out[:, 0]))
    return float(np.clip(probs.mean(), 0.0, 1.0))


def ai_model_finding(rgb: np.ndarray, label: str = "AI-generated image (trained model)",
                     crops: int = 5) -> Finding | None:
    p = predict(rgb, crops)
    if p is None:
        return None
    _, meta = _load()
    t = float(meta["threshold"])
    metrics = meta.get("metrics", {})
    data = meta.get("dataset")
    # Accuracy on the owner's own photos (field test) reflects real uploads best: prefer it.
    acc = metrics.get("field_accuracy", metrics.get("accuracy"))
    trust = ""
    if "field_accuracy" in metrics:
        trust = (f" On a separate set of {metrics.get('n_field', 'everyday')} real-world test images the "
                 f"model was right {acc * 100:.0f}% of the time.")
    elif acc is not None:
        trust = f" On its test set{f' ({data})' if data else ''} the model was right {acc * 100:.0f}% of the time."
    # A weak model must not drive the verdict: its weight follows its measured accuracy.
    # Test-set accuracy overstates real-world accuracy (photos unlike the training data
    # score higher), so even a strong model is capped below "certain".
    if acc is None or acc >= 0.85:
        weight = 0.7
    elif acc >= 0.75:
        weight = 0.5
    else:
        weight = 0.0
        trust += " That is too low to rely on, so this result is shown but not counted in the score."
    return Finding(
        "ai_model", label, f"{p * 100:.0f}% likely AI-generated",
        ramp(p, t, t + (1 - t) * 0.8), weight,
        "A neural network trained on real photos and AI-generated images looked for the "
        "subtle pixel patterns image generators leave behind." + trust +
        " Heavy compression, resizing or screenshots can hide these patterns, and new "
        "generators may not be recognised.",
    )
