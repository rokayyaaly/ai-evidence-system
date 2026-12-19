"""Splicing / inpainting localisation with a trained model (optional).

Trained on Kaggle with training/splice_detector_kaggle.ipynb: a small U-Net that marks, pixel
by pixel, where content may have been pasted in or painted over. The image is resized to the
model's input size (512 x 512); the image-level score is the mean of the most suspicious 1 %
of pixels.

Files: models/splice_detector.onnx + models/splice_detector.json
(or SPLICE_MODEL_PATH / SPLICE_MODEL_URL).
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from .onnx_models import OnnxModel, weight_for_accuracy
from .scoring import Finding, ramp

MODEL = OnnxModel("splice_detector", "SPLICE_MODEL_PATH", "SPLICE_MODEL_URL", {
    "name": "Splice detector",
    "input_size": 512,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "pixel_threshold": 0.5,
    "image_threshold": 0.5,
    "top_fraction": 0.01,
})


def image_score(prob: np.ndarray, top_fraction: float) -> float:
    flat = np.sort(prob.reshape(-1))
    k = max(1, int(len(flat) * top_fraction))
    return float(flat[-k:].mean())


def predict_mask(rgb: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(probability mask at the image's size, image-level score), or None without a model."""
    net, meta = MODEL.load()
    if net is None:
        return None
    size = int(meta["input_size"])
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
    out = MODEL.run(x.transpose(2, 0, 1)[None]).reshape(size, size)
    prob = 1.0 / (1.0 + np.exp(-out)) if meta.get("output", "logit") == "logit" else out
    score = image_score(prob, float(meta["top_fraction"]))
    h, w = rgb.shape[:2]
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR), score


def heatmap(rgb: np.ndarray, prob: np.ndarray, threshold: float, max_side: int = 1000) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        prob = cv2.resize(prob, (rgb.shape[1], rgb.shape[0]))
    base = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    alpha = np.clip((prob - threshold * 0.5) / max(1 - threshold * 0.5, 1e-6), 0, 1)[..., None] * 0.75
    red = np.zeros_like(base)
    red[..., 2] = 255
    out = (base * 0.85 * (1 - alpha) + red * alpha).astype(np.uint8)
    contours, _ = cv2.findContours((prob > threshold).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def splice_model_finding(rgb: np.ndarray) -> tuple[Finding, str] | None:
    """(finding, heatmap data URL) or None without a model."""
    res = predict_mask(rgb)
    if res is None:
        return None
    prob, score = res
    _, meta = MODEL.load()
    t_img, t_px = float(meta["image_threshold"]), float(meta["pixel_threshold"])
    metrics = meta.get("metrics", {})
    acc = metrics.get("image_accuracy", metrics.get("accuracy"))
    weight = weight_for_accuracy(acc, full=0.6)
    area = float((prob > t_px).mean())
    trust = f" On its test set it told edited from untouched images apart {acc * 100:.0f}% of the time." if acc is not None else ""
    if weight == 0:
        trust += " That is too low to rely on, so this result is shown but not counted in the score."
    finding = Finding(
        "splice_model", "Pasted-in regions (trained model)",
        f"score {score * 100:.0f}%" + (f", {area * 100:.1f}% of the image marked" if score >= t_img else ""),
        ramp(score, t_img, t_img + (1 - t_img) * 0.7), weight,
        "A neural network trained on spliced and retouched photos marked where content may "
        "have been pasted in or painted over (see the heatmap)." + trust +
        " Strong compression, resizing and unusual lighting can cause false marks.",
    )
    return finding, heatmap(rgb, prob, t_px)
