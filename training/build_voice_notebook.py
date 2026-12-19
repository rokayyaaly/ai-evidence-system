"""Builds training/voice_detector_kaggle.ipynb.

The audio feature code is copied from backend/detectors/audio_features.py, so the notebook and
the website always compute identical features.

Usage: python training/build_voice_notebook.py training/voice_detector_kaggle.ipynb
"""
import sys
from pathlib import Path

from _nb import Notebook

FEATURES = (Path(__file__).resolve().parents[1] / "backend" / "detectors" / "audio_features.py").read_text(encoding="utf-8")
FEATURES = FEATURES.split('"""', 2)[2].lstrip()     # drop the module docstring

nb = Notebook()

nb.md(r"""
# Synthetic voice detector: training notebook (Kaggle)

Trains a small network (EfficientNet-B0 on log-mel spectrograms, about 16 MB) to tell **real speech**
from **AI-generated speech** (text-to-speech and voice cloning). The website scores up to three
4-second clips of each recording and averages them.

**Before you start (Kaggle sidebar, Settings):**
1. **Accelerator:** GPU (P100 or T4).
2. **Internet:** On.
3. **Add Input:** one or more datasets of real and fake speech (see the next cell).

**Output:** `voice_detector.onnx` and `voice_detector.json` in `/kaggle/working`. Put both in the
project's `models/` folder.

Runtime: about 1–2 hours on a P100, depending on the data and `EPOCHS`.
""")

nb.md(r"""
## 1. Choose your data

Mix several sources: a model trained on one dataset learns that dataset's quirks.
Search Kaggle for:

* **"Fake-or-Real (FoR) dataset"**: folders `real` / `fake`, many TTS systems.
* **"In-the-Wild audio deepfake"**: real and fake speech of public figures from the internet
  (closest to real uploads); comes with a `meta.csv` (`label` is `spoof` or `bona-fide`).
* **"ASVspoof 2019 LA"**: the research benchmark; labels are in protocol `.txt` files, which this
  notebook reads automatically.

Labels come from, in order: protocol files (ASVspoof), a CSV (`CSV_PATH`), then folder names
(`real`/`bonafide`… vs `fake`/`spoof`…). Check the counts printed below.

**Field test (recommended):** a small dataset of your own with `real/` and `fake/` folders (voice notes
you recorded, and clips you generated with current voice-cloning tools). Set `FIELD_TEST_DIR`.
""")

nb.code(r"""
# ---- settings: edit these ------------------------------------------------
DATA_ROOT = "/kaggle/input"
DATASET_NAME = "describe your datasets here"   # shown in the report

REAL_WORDS = {"real", "bonafide", "bona-fide", "bona_fide", "genuine", "human", "original", "authentic"}
FAKE_WORDS = {"fake", "spoof", "spoofed", "synthetic", "generated", "ai", "deepfake", "tts", "cloned", "vc"}

CSV_PATH = None              # e.g. "/kaggle/input/in-the-wild/meta.csv" (else auto-detected meta.csv files)
CSV_FILE_COL = "file"
CSV_LABEL_COL = "label"
CSV_FAKE_VALUES = {"spoof", "fake", "1", "synthetic", "deepfake"}

FIELD_TEST_DIR = None        # your own real/ and fake/ clips (never trained on)

MAX_PER_CLASS = 25_000
EPOCHS = 8
BATCH_SIZE = 64
LR = 3e-4
NOISE_AUG_PROB = 0.4         # add background noise
PHONE_AUG_PROB = 0.3         # band-limit like a phone call / voice note
SEED = 42
# ---------------------------------------------------------------------------
""")

nb.code(r"""
!pip install -q timm onnx "opencv-python-headless>=4.10" soundfile
""")

nb.code(r"""
import json, os, random, re, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import timm
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| torch", torch.__version__)
assert DEVICE == "cuda", "Turn on a GPU accelerator in the notebook settings."
""")

nb.md(r"""
## 2. Audio features (identical to the website)

This cell is copied from the website's `backend/detectors/audio_features.py`. Don't edit it here.
""")

nb.code(FEATURES)

nb.md("## 3. Find and label the recordings")

nb.code(r"""
EXTS = {".wav", ".flac", ".mp3", ".ogg"}
root = Path(DATA_ROOT)
audio = [p for p in root.rglob("*") if p.suffix.lower() in EXTS]
by_stem = {}
for p in audio:
    by_stem.setdefault(p.stem, []).append(p)
labels = {}

# a) ASVspoof-style protocol files: "... <file id> ... bonafide|spoof" per line
for proto in root.rglob("*.txt"):
    if "protocol" not in str(proto).lower() and "cm" not in proto.name.lower():
        continue
    try:
        lines = proto.read_text(errors="ignore").splitlines()
    except Exception:
        continue
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[-1] in ("bonafide", "spoof"):
            for p in by_stem.get(parts[1], []):
                labels[p] = int(parts[-1] == "spoof")

# b) CSV metadata (e.g. In-the-Wild meta.csv)
csvs = [Path(CSV_PATH)] if CSV_PATH else list(root.rglob("meta*.csv"))
for c in csvs:
    try:
        meta = pd.read_csv(c)
    except Exception:
        continue
    if CSV_FILE_COL in meta and CSV_LABEL_COL in meta:
        for f, lab in zip(meta[CSV_FILE_COL].astype(str), meta[CSV_LABEL_COL].astype(str)):
            for p in by_stem.get(Path(f).stem, []):
                if p not in labels:
                    labels[p] = int(lab.strip().lower() in CSV_FAKE_VALUES)

# c) folder names
def folder_label(p):
    for part in reversed([x.lower() for x in p.parts[:-1]]):
        if part in FAKE_WORDS: return 1
        if part in REAL_WORDS: return 0
    return None

field = Path(FIELD_TEST_DIR) if FIELD_TEST_DIR else None
rows, unlabeled = [], 0
for p in audio:
    if field and field in p.parents:
        continue
    y = labels.get(p, folder_label(p))
    if y is None: unlabeled += 1
    else: rows.append((str(p), y, p.relative_to(root).parts[0]))
df = pd.DataFrame(rows, columns=["path", "label", "source"])
print(f"recordings without a label: {unlabeled}")
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))
assert df.label.nunique() == 2, "Need both real and fake speech."
""")

nb.code(r"""
# Fair share of each class's quota per dataset, then train / calibration / test.
# Speakers can repeat across files; splitting by file is a known optimistic bias, so trust the
# field test most.
def fair_sample(g, cap):
    sizes = g.groupby("source").size().sort_values()
    take, left = {}, cap
    for i, (src, n) in enumerate(sizes.items()):
        take[src] = min(n, left // (len(sizes) - i)); left -= take[src]
    return pd.concat([g[g.source == s].sample(k, random_state=SEED) for s, k in take.items()])

per_class = min(MAX_PER_CLASS, df.label.value_counts().min())
df = pd.concat([fair_sample(g, per_class) for _, g in df.groupby("label")]).reset_index(drop=True)
train_df, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
calib_df, test_df = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
print(f"train {len(train_df)}  calibration {len(calib_df)}  test {len(test_df)}")
""")

nb.md(r"""
## 4. Data pipeline

Training uses random 4-second clips. Some get background noise or a phone-like band limit, because
uploaded voice notes rarely sound like studio recordings.
""")

nb.code(r"""
def read_segment(path, seconds=CLIP_SECONDS, random_start=True):
    info = sf.info(path)
    sr = info.samplerate
    need = int(seconds * sr)
    start = random.randint(0, max(0, info.frames - need)) if random_start else 0
    x, sr = sf.read(path, start=start, frames=need, dtype="float32", always_2d=True)
    return to_mono(x), sr

def add_noise(y, snr_db):
    p = np.mean(y ** 2) + 1e-9
    return y + np.random.randn(len(y)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))

def band_limit(y, cutoff_hz):
    spec = np.fft.rfft(y)
    spec[int(cutoff_hz / (SAMPLE_RATE / 2) * (len(spec) - 1)):] = 0
    return np.fft.irfft(spec, len(y)).astype(np.float32)

class Clips(Dataset):
    def __init__(self, frame, train):
        self.paths, self.labels, self.train = frame.path.tolist(), frame.label.tolist(), train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            x, sr = read_segment(self.paths[i], random_start=self.train)
            y = fit_clip(resample(x, sr))
        except Exception:
            y = np.zeros(CLIP_SAMPLES, np.float32)
        if self.train:
            if random.random() < NOISE_AUG_PROB:
                y = add_noise(y, random.uniform(10, 40))
            if random.random() < PHONE_AUG_PROB:
                y = band_limit(y, random.uniform(3400, 7000))
        return torch.from_numpy(log_mel(y)[None]), torch.tensor(self.labels[i], dtype=torch.float32)

workers = min(8, os.cpu_count() or 2)
train_dl = DataLoader(Clips(train_df, True), BATCH_SIZE, shuffle=True, num_workers=workers,
                      pin_memory=True, drop_last=True, persistent_workers=True)
calib_dl = DataLoader(Clips(calib_df, False), BATCH_SIZE * 2, num_workers=workers)
""")

nb.md("## 5. Train")

nb.code(r"""
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1, in_chans=1).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl), pct_start=0.1)
loss_fn = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

@torch.no_grad()
def predict_dl(dl):
    model.eval(); ps, ys = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(torch.sigmoid(model(x.to(DEVICE)).float().squeeze(1)).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()

best_auc, best_state = -1, None
for epoch in range(EPOCHS):
    model.train(); t0 = time.time(); total = 0.0
    for step, (x, y) in enumerate(train_dl):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x).squeeze(1), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        total += loss.item()
    p, y = predict_dl(calib_dl)
    auc = roc_auc_score(y, p)
    print(f"epoch {epoch + 1}: loss {total / len(train_dl):.4f} | calib AUC {auc:.4f} | {time.time() - t0:.0f}s")
    if auc > best_auc:
        best_auc, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
""")

nb.md(r"""
## 6. Evaluate exactly like the website

Whole recordings (up to 60 s), up to three 4-second clips each, averaged.
""")

nb.code(r"""
@torch.no_grad()
def predict_file(path, noise_snr=None):
    x, sr = sf.read(path, frames=60 * sf.info(path).samplerate, dtype="float32", always_2d=True)
    y = resample(to_mono(x), sr)
    if noise_snr is not None:
        y = add_noise(y, noise_snr)
    clips = [log_mel(fit_clip(y, s))[None] for s in clip_starts(len(y), 3)]
    xb = torch.from_numpy(np.stack(clips)).to(DEVICE)
    return float(torch.sigmoid(model(xb).float()).mean())

def predict_frame(frame, **kw):
    model.eval(); out = []
    for p in frame.path:
        try: out.append(predict_file(p, **kw))
        except Exception: out.append(0.5)
    return np.array(out)

p_cal = predict_frame(calib_df); y_cal = calib_df.label.values
grid = np.linspace(0.05, 0.95, 91)
bal = [(recall_score(y_cal, p_cal > t) + recall_score(1 - y_cal, p_cal <= t)) / 2 for t in grid]
THRESHOLD = float(grid[int(np.argmax(bal))])

p_test = predict_frame(test_df); y_test = test_df.label.values
pred = p_test > THRESHOLD
fpr, tpr, _ = roc_curve(y_test, p_test)
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "auc": float(roc_auc_score(y_test, p_test)),
    "eer": float(fpr[np.nanargmin(np.abs(1 - tpr - fpr))]),
    "false_alarm_rate": float((pred & (y_test == 0)).sum() / max((y_test == 0).sum(), 1)),
    "n_test": int(len(y_test)),
}
metrics["accuracy_with_noise_20db"] = float(accuracy_score(y_test, predict_frame(test_df, noise_snr=20) > THRESHOLD))

if FIELD_TEST_DIR:
    fr = []
    for p in Path(FIELD_TEST_DIR).rglob("*"):
        if p.suffix.lower() in EXTS and folder_label(p) is not None:
            fr.append((str(p), folder_label(p)))
    field_df = pd.DataFrame(fr, columns=["path", "label"])
    p_f = predict_frame(field_df)
    metrics["field_accuracy"] = float(accuracy_score(field_df.label, p_f > THRESHOLD))
    metrics["n_field"] = int(len(field_df))
    field_df["p_fake"] = p_f
    print(field_df.sort_values("p_fake").to_string(index=False))

print("threshold", round(THRESHOLD, 3)); print(json.dumps(metrics, indent=2))
""")

nb.md("## 7. Export to ONNX and check it on OpenCV")

nb.code(r"""
out_dir = Path("/kaggle/working"); out_dir.mkdir(exist_ok=True)
onnx_path = out_dir / "voice_detector.onnx"
export_model = model.float().cpu().eval()
dummy = torch.randn(1, 1, N_MELS, FRAMES)
kwargs = dict(input_names=["input"], output_names=["logit"], opset_version=17)
try:
    torch.onnx.export(export_model, dummy, str(onnx_path), dynamo=False, **kwargs)
except TypeError:
    torch.onnx.export(export_model, dummy, str(onnx_path), **kwargs)

import cv2
net = cv2.dnn.readNetFromONNX(str(onnx_path))
sample = Clips(test_df.head(8), False)
check = torch.stack([sample[i][0] for i in range(len(sample))])
with torch.no_grad():
    ref = export_model(check).numpy().ravel()
got = []
for x in check.numpy():
    net.setInput(x[None]); got.append(float(net.forward().ravel()[0]))
diff = float(np.abs(ref - np.array(got)).max())
print("cv2", cv2.__version__, "| max difference PyTorch vs OpenCV:", diff)
assert diff < 1e-3, "OpenCV output differs from PyTorch: do not use this file"
print(f"model size: {onnx_path.stat().st_size / 1e6:.1f} MB")

meta = {
    "name": "Synthetic voice detector (EfficientNet-B0)",
    "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "sample_rate": SAMPLE_RATE, "n_mels": N_MELS, "frames": FRAMES, "clip_seconds": CLIP_SECONDS,
    "clips": 3, "output": "logit", "threshold": round(THRESHOLD, 4),
    "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
    "dataset": DATASET_NAME,
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(out_dir / "voice_detector.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print("\nDone. Download voice_detector.onnx and voice_detector.json from the Output tab.")
""")

nb.md(r"""
## 8. Put the model on the website

Copy `voice_detector.onnx` and `voice_detector.json` into the project's `models/` folder, commit and
push. `/api/health` then shows `"voice_model": {"installed": true, ...}` and audio reports gain a
**Synthetic voice** finding.

**Check the numbers first:** aim for `accuracy` 0.85+ and, above all, a good `field_accuracy` on your own
recordings. Voice-cloning tools change quickly; retrain with fresh fake samples now and then.
""")

nb.save(sys.argv[1])
