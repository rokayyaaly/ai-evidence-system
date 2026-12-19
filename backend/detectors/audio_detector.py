"""Audio forensics.

Checks:
  - Background-noise consistency: a recording made in one place keeps a
    steady noise floor; a sudden step suggests audio from elsewhere was
    joined in.
  - Digital silence: runs of exact zeros inside a recording. Real
    microphones never produce them; editors insert them.
  - Splice clicks: sample-level jumps typical of a cut without a crossfade.
  - Bandwidth: content that stops far below the file's sample rate was
    upsampled from a lower-quality source (e.g. a phone call).

Detecting synthetic (AI-cloned) voices needs a trained model; see README.
"""

import base64
import io

import cv2
import numpy as np
import soundfile as sf

from .scoring import Finding, combine, ramp
from .voice_model import voice_model_finding

MAX_SECONDS = 600


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, 1e-9))


def _spectrogram(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    n = 1024
    hop = max(n // 2, len(x) // 1200)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    return spec, freqs


def _spectrogram_image(spec: np.ndarray) -> str:
    db = _db(spec.T[::-1])  # low frequencies at the bottom
    top = np.percentile(db, 99.5)
    img = np.clip((db - (top - 80)) / 80.0 * 255.0, 0, 255).astype(np.uint8)
    img = cv2.resize(img, (min(1200, max(900, img.shape[1])), 256), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    ok, buf = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _zero_runs(x: np.ndarray, sr: int) -> list[float]:
    """Start times of runs of exact digital zero (>= 30 ms) not at the ends."""
    zero = x == 0
    if not zero.any():
        return []
    edges = np.diff(np.concatenate(([0], zero.astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    min_len = int(0.03 * sr)
    margin = int(0.25 * sr)
    return [round(s / sr, 2) for s, e in zip(starts, ends)
            if e - s >= min_len and s > margin and e < len(x) - margin]


def analyze_audio(data: bytes, ext: str = ".wav") -> dict:
    try:
        info = sf.info(io.BytesIO(data))
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True,
                        frames=int(MAX_SECONDS * info.samplerate))
    except Exception as e:  # libsndfile raises its own error types
        raise ValueError(f"Could not decode this audio file ({e}).") from e

    channels = x.shape[1]
    x = x.mean(axis=1)
    if len(x) < sr // 2:
        raise ValueError("The recording is too short to analyse (under half a second).")
    duration = len(x) / sr
    findings = []

    # Noise floor per second: the quietest 10 % of 50 ms frames.
    fl = int(0.05 * sr)
    rms = np.sqrt(np.mean(x[: len(x) // fl * fl].reshape(-1, fl) ** 2, axis=1))
    per_sec = 20
    floors = [np.percentile(_db(rms[k:k + per_sec]), 10)
              for k in range(0, len(rms) - per_sec + 1, per_sec)]
    floors = [f for f in floors if f > -100]  # ignore pure digital silence
    jumps = []
    if len(floors) >= 3:
        f = np.array(floors)
        steps = np.abs(np.diff(f))
        jumps = [k + 1 for k in np.where(steps > 10)[0]]
        findings.append(Finding(
            "noise_floor", "Background-noise consistency",
            f"{len(jumps)} abrupt change(s)"
            + (f" near {', '.join(f'{j}s' for j in jumps[:6])}" if jumps else "")
            + f"; floor {f.min():.0f} to {f.max():.0f} dB",
            ramp(len(jumps), 0, 3), 0.6,
            "A steady background hum or hiss that suddenly changes level suggests "
            "audio recorded somewhere else was joined in at that point.",
        ))

    silences = _zero_runs(x, sr)
    findings.append(Finding(
        "digital_silence", "Inserted digital silence",
        f"{len(silences)} run(s)" + (f" at {', '.join(f'{t}s' for t in silences[:6])}" if silences else ""),
        ramp(len(silences), 0, 2), 0.65,
        "Stretches of perfect zero inside a recording. Microphones always pick up "
        "some noise, so exact silence is usually added by editing software.",
    ))

    d = np.abs(np.diff(x))
    win = 2048
    n = len(d) // win * win
    if n:
        blocks = d[:n].reshape(-1, win)
        local = np.median(blocks, axis=1, keepdims=True) + 1e-4
        clicks = int(np.sum((blocks > 40 * local) & (blocks > 0.2)))
    else:
        clicks = 0
    per_min = clicks / max(duration / 60.0, 1e-6)
    findings.append(Finding(
        "clicks", "Splice clicks", f"{clicks} ({per_min:.1f} per minute)",
        ramp(per_min, 1, 8), 0.4,
        "Sudden jumps between neighbouring samples, the click left when audio is cut "
        "without a crossfade. Plosives and handling noise can also cause a few.",
    ))

    spec, freqs = _spectrogram(x, sr)
    mean_db = _db(spec.mean(axis=0))
    nyquist = sr / 2
    above = np.where(mean_db > mean_db.max() - 60)[0]
    cutoff = float(freqs[above[-1]]) if above.size else nyquist
    narrow = sr >= 22050 and cutoff < 0.45 * nyquist
    findings.append(Finding(
        "bandwidth", "Frequency bandwidth",
        f"content up to {cutoff / 1000:.1f} kHz of {nyquist / 1000:.1f} kHz possible",
        0.6 if narrow else 0.0, 0.35,
        "Content that stops far below the file's capacity means it was upsampled from "
        "a lower-quality source (e.g. a phone call), so it is not the original file."
        if narrow else "The bandwidth matches the file's sample rate.",
    ))

    voice = voice_model_finding(x, sr)
    if voice is not None:
        findings.append(voice)

    peak = float(np.max(np.abs(x)))
    clipped = float(np.mean(np.abs(x) >= 0.999))
    result = combine(findings)
    result.update({
        "kind": "audio",
        "properties": {
            "sample_rate": sr, "channels": channels, "duration_s": round(duration, 2),
            "format": info.format, "subtype": info.subtype,
            "peak_dbfs": round(float(_db(np.array([peak]))[0]), 1),
            "clipped_share": round(clipped, 5),
            "truncated": info.frames > len(x),
        },
        "visuals": {"spectrogram": _spectrogram_image(spec)},
    })
    return result
