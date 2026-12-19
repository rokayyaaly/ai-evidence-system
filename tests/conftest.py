import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _scene(seed: int = 0, size=(480, 640)) -> np.ndarray:
    """A photo-like test image: random shapes, gradients and sensor-like noise."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
    for _ in range(120):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), color, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 50)), y + int(rng.integers(5, 50))), color, -1)
    noisy = img.astype(np.float32) + rng.normal(0, 3, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _jpeg(arr: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


@pytest.fixture
def photo_jpeg() -> bytes:
    return _jpeg(_scene())


@pytest.fixture
def cloned_jpeg() -> bytes:
    arr = _scene()
    arr[300:420, 420:580] = arr[40:160, 60:220]
    return _jpeg(arr)


@pytest.fixture
def ai_png() -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a cat, Steps: 30, Sampler: Euler a, Model: sdxl")
    buf = io.BytesIO()
    Image.fromarray(_scene(1)).save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def _wav(x: np.ndarray, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _speechish(seconds: int, sr: int = 22050) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(sr * seconds) / sr
    env = np.clip(np.sin(2 * np.pi * 0.7 * t), 0, 1)
    return 0.3 * np.sin(2 * np.pi * 220 * t) * env + rng.normal(0, 0.003, len(t))


@pytest.fixture
def clean_wav() -> bytes:
    return _wav(_speechish(10))


@pytest.fixture
def edited_wav() -> bytes:
    sr = 22050
    x = _speechish(10, sr)
    rng = np.random.default_rng(1)
    x[5 * sr:8 * sr] += rng.normal(0, 0.05, 3 * sr)  # segment from a noisier room
    x[2 * sr:int(2.4 * sr)] = 0  # inserted digital silence
    return _wav(x, sr)


def _video(tmp_path: Path, cut: bool) -> bytes:
    path = tmp_path / ("cut.avi" if cut else "cont.avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    for i in range(100):
        frame = np.full((240, 320, 3), 70, np.uint8)
        x = (i * 2) % 260
        if cut and i >= 50:
            frame[:] = 200
            x = (x + 120) % 260
        cv2.rectangle(frame, (x, 100), (x + 50, 150), (0, 0, 255), -1)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


@pytest.fixture
def continuous_video(tmp_path) -> bytes:
    return _video(tmp_path, cut=False)


@pytest.fixture
def cut_video(tmp_path) -> bytes:
    return _video(tmp_path, cut=True)


@pytest.fixture(autouse=True)
def no_ai_model(tmp_path_factory, monkeypatch):
    """Tests run without a trained model unless they install one themselves."""
    from backend.detectors import ai_model
    monkeypatch.setenv("AI_MODEL_PATH", str(tmp_path_factory.mktemp("nomodel") / "none.onnx"))
    monkeypatch.delenv("AI_MODEL_URL", raising=False)
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)
    from backend.detectors import splice_model, voice_model
    none_dir = tmp_path_factory.mktemp("nomodels")
    for mod, env in ((splice_model, "SPLICE_MODEL"), (voice_model, "VOICE_MODEL")):
        monkeypatch.setenv(f"{env}_PATH", str(none_dir / "none.onnx"))
        monkeypatch.delenv(f"{env}_URL", raising=False)
        mod.MODEL.reset()
    yield
    ai_model._state.update(loaded=False, session=None, meta=None, error=None)
    splice_model.MODEL.reset()
    voice_model.MODEL.reset()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend import config
    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path / "evidence"))
    from backend import app as app_module
    from backend.ratelimit import RateLimiter
    monkeypatch.setattr(app_module, "limiter", RateLimiter("0"))   # tests opt in to limits
    return TestClient(app_module.app)
