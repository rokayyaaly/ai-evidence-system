import io

import cv2
import numpy as np
from PIL import Image

from backend.analyzer import analyze_bytes


def _smooth_render() -> bytes:
    """A clean, noise-free picture with no metadata, like many AI images."""
    h, w = 540, 960
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 200 - 120 * y
    img[..., 1] = 120 + 80 * x
    img[..., 2] = 90 + 100 * (1 - y) * x
    img = img.astype(np.uint8)
    cv2.circle(img, (300, 270), 120, (240, 200, 120), -1)
    cv2.rectangle(img, (600, 150), (820, 400), (60, 90, 200), -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "WEBP", quality=90)
    return buf.getvalue()


def test_noise_free_image_without_metadata_needs_review():
    r = analyze_bytes(_smooth_render())
    ids = {f["id"] for f in r["findings"]}
    assert "synthetic_hint" in ids
    assert r["level"] == "medium"


def test_camera_like_photo_gets_no_hint(photo_jpeg):
    r = analyze_bytes(photo_jpeg)
    assert "synthetic_hint" not in {f["id"] for f in r["findings"]}
