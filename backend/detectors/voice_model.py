"""Synthetic / AI-cloned voice detection with a trained model (optional).

Trained on Kaggle with training/voice_detector_kaggle.ipynb. Input: an 80 x 398 log-mel
spectrogram of a 4-second, 16 kHz clip (see audio_features.py, shared with the notebook).
Up to three clips (start, middle, end) are scored and averaged.

Files: models/voice_detector.onnx + models/voice_detector.json
(or VOICE_MODEL_PATH / VOICE_MODEL_URL).
"""

from __future__ import annotations

import numpy as np

from . import audio_features as af
from .onnx_models import OnnxModel, weight_for_accuracy
from .scoring import Finding, ramp

MODEL = OnnxModel("voice_detector", "VOICE_MODEL_PATH", "VOICE_MODEL_URL", {
    "name": "Synthetic voice detector",
    "output": "logit",
    "threshold": 0.5,
})


def predict(x: np.ndarray, sr: int) -> float | None:
    """Probability (0-1) that mono audio `x` at `sr` Hz is synthetic speech, or None."""
    net, meta = MODEL.load()
    if net is None:
        return None
    y = af.resample(af.to_mono(x), sr)
    probs = []
    for start in af.clip_starts(len(y), int(meta.get("clips", 3))):
        feats = af.log_mel(af.fit_clip(y, start))[None, None]      # (1, 1, mels, frames)
        out = MODEL.run(feats).reshape(-1)
        if out.size == 2:
            e = np.exp(out - out.max())
            probs.append(float(e[1] / e.sum()))
        elif meta.get("output") == "probability":
            probs.append(float(out[0]))
        else:
            probs.append(float(1.0 / (1.0 + np.exp(-out[0]))))
    return float(np.clip(np.mean(probs), 0.0, 1.0))


def voice_model_finding(x: np.ndarray, sr: int) -> Finding | None:
    p = predict(x, sr)
    if p is None:
        return None
    _, meta = MODEL.load()
    t = float(meta["threshold"])
    metrics = meta.get("metrics", {})
    acc = metrics.get("field_accuracy", metrics.get("accuracy"))
    weight = weight_for_accuracy(acc)
    trust = f" On its test set the model was right {acc * 100:.0f}% of the time." if acc is not None else ""
    if weight == 0:
        trust += " That is too low to rely on, so this result is shown but not counted in the score."
    return Finding(
        "voice_model", "Synthetic voice (trained model)", f"{p * 100:.0f}% likely synthetic",
        ramp(p, t, t + (1 - t) * 0.8), weight,
        "A neural network trained on real and AI-generated speech (text-to-speech and voice "
        "cloning) listened for the artefacts speech generators leave." + trust +
        " Music, heavy noise or phone-call quality can confuse it, and new voice generators "
        "may not be recognised.",
    )
