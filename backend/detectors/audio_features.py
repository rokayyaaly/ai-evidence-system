"""Audio features for the synthetic-voice model: pure NumPy, no other dependencies.

This file is copied verbatim into training/voice_detector_kaggle.ipynb, so the website and
the training notebook compute exactly the same features. Change it only together with a
retrained model.
"""

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
WIN = 400          # 25 ms
HOP = 160          # 10 ms
N_MELS = 80
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
FRAMES = 1 + (CLIP_SAMPLES - WIN) // HOP       # 398 frames per 4 s clip


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x: np.ndarray, sr: int, target: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited resampling with the FFT (exact for the clip lengths used here)."""
    x = np.asarray(x, dtype=np.float32)
    if sr == target or len(x) == 0:
        return x
    n_out = max(1, int(round(len(x) * target / sr)))
    spec = np.fft.rfft(x.astype(np.float64))
    n_bins = n_out // 2 + 1
    if n_bins <= len(spec):
        spec = spec[:n_bins]
    else:
        spec = np.concatenate([spec, np.zeros(n_bins - len(spec), complex)])
    return (np.fft.irfft(spec, n_out) * (n_out / len(x))).astype(np.float32)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(_hz_to_mel(20.0), _hz_to_mel(sr / 2), n_mels + 2)
    hz = _mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
        fb[i] *= 2.0 / max(hi - lo, 1e-9)      # equal-area (Slaney) normalisation
    return fb


_FB = mel_filterbank()
_WINDOW = np.hanning(WIN + 1)[:-1].astype(np.float32)   # periodic Hann


def fit_clip(x: np.ndarray, start: int = 0) -> np.ndarray:
    """Exactly CLIP_SAMPLES samples from `start`; short audio is repeated to fill the clip."""
    if len(x) == 0:
        return np.zeros(CLIP_SAMPLES, np.float32)
    if len(x) < CLIP_SAMPLES:
        x = np.tile(x, int(np.ceil(CLIP_SAMPLES / len(x))))
        start = 0
    return x[start:start + CLIP_SAMPLES].astype(np.float32)


def log_mel(clip: np.ndarray) -> np.ndarray:
    """(N_MELS, FRAMES) log-mel spectrogram of a CLIP_SAMPLES clip, normalised per clip."""
    clip = clip.astype(np.float32)
    clip = clip - clip.mean()
    peak = np.abs(clip).max()
    if peak > 0:
        clip = clip / peak * 0.9                      # loudness does not matter
    idx = np.arange(WIN)[None, :] + HOP * np.arange(FRAMES)[:, None]
    frames = clip[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = np.log(power @ _FB.T + 1e-6).T             # (N_MELS, FRAMES)
    return ((mel - mel.mean()) / (mel.std() + 1e-5)).astype(np.float32)


def clip_starts(n_samples: int, count: int = 3) -> list[int]:
    """Up to `count` evenly spread clip start positions (start, middle, end)."""
    if n_samples <= CLIP_SAMPLES:
        return [0]
    last = n_samples - CLIP_SAMPLES
    return sorted({int(round(last * i / max(count - 1, 1))) for i in range(count)})
