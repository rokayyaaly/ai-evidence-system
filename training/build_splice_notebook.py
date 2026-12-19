"""Builds training/splice_detector_kaggle.ipynb.

Usage: python training/build_splice_notebook.py training/splice_detector_kaggle.ipynb
"""
import sys

from _nb import Notebook

nb = Notebook()

nb.md(r"""
# Splice / inpainting detector: training notebook (Kaggle)

Trains a small **U-Net** (EfficientNet-B0 encoder, about 16 MB) that marks, pixel by pixel, where
content was **pasted into a photo** (splicing) or **painted over** (inpainting, object removal).
The website shows its output as a heatmap and uses it in the risk score.

**Before you start (Kaggle sidebar, Settings):**
1. **Accelerator:** GPU (P100 or T4).
2. **Internet:** On.
3. **Add Input:** a tampering dataset **with ground-truth masks** (see the next cell).

**Output:** `splice_detector.onnx` and `splice_detector.json` in `/kaggle/working`. Put both in the
project's `models/` folder.

Runtime: about 1 hour on a P100 with CASIA v2 and the default `EPOCHS`.
""")

nb.md(r"""
## 1. Choose your data

You need **tampered images with masks** (white = edited pixels) and ideally **authentic images**
too, so the model learns what untouched photos look like. Good Kaggle datasets: search for
**"CASIA 2.0"** (with its *Groundtruth* folder), **"IMD2020"**, **"DEFACTO"** or **"COVERAGE"**.
You can add several.

Images are sorted by their folder names: folders like `Tp`, `tampered`, `fake` hold edited images,
`Au`, `authentic`, `real` hold untouched ones, and `gt`, `groundtruth`, `mask` hold masks. A mask is
matched to its image by file name (`photo.jpg` ↔ `photo_gt.png`, `photo_mask.png` or `photo.png`).
Check the counts printed below; edit the word lists if your dataset uses other names.
""")

nb.code(r"""
# ---- settings: edit these ------------------------------------------------
DATA_ROOT = "/kaggle/input"
DATASET_NAME = "describe your dataset here"   # shown to users in the report

TAMPERED_WORDS = {"tp", "tampered", "tamper", "fake", "forged", "forgery", "spliced", "manipulated", "edited"}
AUTHENTIC_WORDS = {"au", "authentic", "real", "original", "pristine", "genuine"}
MASK_WORDS = {"gt", "groundtruth", "ground_truth", "ground-truth", "mask", "masks"}
MASK_SUFFIXES = ["_gt", "_mask", "-mask", "_groundtruth", ""]

MAX_AUTHENTIC = 8_000          # cap on untouched images (they are easy to collect)
EPOCHS = 20
BATCH_SIZE = 16
LR = 3e-4
IMG_SIZE = 512                 # must match the website (input_size in the JSON)
TOP_FRACTION = 0.01            # image score = mean of the most suspicious 1 % of pixels
SEED = 42
# ---------------------------------------------------------------------------
""")

nb.code(r"""
!pip install -q timm onnx "opencv-python-headless>=4.10"
""")

nb.code(r"""
import io, json, os, random, time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| torch", torch.__version__, "| timm", timm.__version__)
assert DEVICE == "cuda", "Turn on a GPU accelerator in the notebook settings."
""")

nb.md("## 2. Find images and masks")

nb.code(r"""
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

def role(p: Path):
    for part in reversed([x.lower() for x in p.parts[:-1]]):
        if part in MASK_WORDS or "groundtruth" in part or "ground truth" in part or part.endswith("_mask") or part.endswith("masks"):
            return "mask"
        if part in TAMPERED_WORDS:
            return "tampered"
        if part in AUTHENTIC_WORDS:
            return "authentic"
    return None

def key(stem: str):
    s = stem.lower()
    for suf in MASK_SUFFIXES:
        if suf and s.endswith(suf):
            return s[: -len(suf)]
    return s

files = {"mask": [], "tampered": [], "authentic": []}
unsorted = 0
for p in Path(DATA_ROOT).rglob("*"):
    if p.suffix.lower() in EXTS:
        r = role(p)
        if r: files[r].append(p)
        else: unsorted += 1
print({k: len(v) for k, v in files.items()}, "| not sorted:", unsorted)

masks = {}
for m in files["mask"]:
    masks.setdefault(key(m.stem), m)
rows, missing = [], []
for p in files["tampered"]:
    m = masks.get(p.stem.lower()) or masks.get(key(p.stem))
    if m is None: missing.append(p)
    else: rows.append((str(p), str(m), 1))
authentic = random.Random(SEED).sample(files["authentic"], min(MAX_AUTHENTIC, len(files["authentic"])))
rows += [(str(p), "", 0) for p in authentic]
df = pd.DataFrame(rows, columns=["path", "mask", "label"])
print(f"tampered with mask: {(df.label == 1).sum()} | tampered without mask (skipped): {len(missing)} | authentic: {(df.label == 0).sum()}")
for p in missing[:5]:
    print("   no mask for:", p)
assert (df.label == 1).sum() > 50, "Found almost no tampered images with masks: check the word lists and MASK_SUFFIXES."
""")

nb.code(r"""
# Masks should be mostly black (edited areas are usually small). A mean above 0.5 suggests
# inverted masks, which this cell fixes automatically.
sample = df[df.label == 1].sample(min(200, (df.label == 1).sum()), random_state=SEED)
cover = [ (cv2.imread(m, cv2.IMREAD_GRAYSCALE) > 127).mean() for m in sample["mask"] ]
INVERT_MASKS = float(np.mean(cover)) > 0.5
print(f"average edited area: {np.mean(cover):.3f} -> invert masks: {INVERT_MASKS}")

train_df, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
calib_df, test_df = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
print(f"train {len(train_df)}  calibration {len(calib_df)}  test {len(test_df)}")
""")

nb.code(r"""
# Quick look: images with their masks
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for ax_img, ax_m, (_, r) in zip(axes[0], axes[1], train_df[train_df.label == 1].sample(6, random_state=SEED).iterrows()):
    ax_img.imshow(cv2.cvtColor(cv2.imread(r.path), cv2.COLOR_BGR2RGB)); ax_img.axis("off")
    ax_m.imshow(cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE), cmap="gray"); ax_m.axis("off")
plt.tight_layout(); plt.show()
""")

nb.md(r"""
## 3. Data pipeline

The website resizes the whole photo to 512 × 512 with OpenCV's area interpolation, so training does
exactly the same. Images are randomly re-saved as JPEG and rescaled first, because uploads usually
have been.
""")

nb.code(r"""
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

def load(path, mask_path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if mask_path:
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        m = np.zeros((h, w), np.uint8) if m is None else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        m = (m > 127).astype(np.float32)
        if INVERT_MASKS: m = 1.0 - m
    else:
        m = np.zeros((h, w), np.float32)
    return rgb, m

def jpeg(rgb, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def to_input(rgb):
    # identical to the website: area resize to IMG_SIZE, scale to 0-1, ImageNet normalisation
    x = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())

def to_target(m):
    return torch.from_numpy(cv2.resize(m, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)[None].copy())

class Pairs(Dataset):
    def __init__(self, frame, train, jpeg_q=None):
        self.rows = frame.to_dict("records"); self.train = train; self.jpeg_q = jpeg_q
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        rgb, m = load(r["path"], r["mask"])
        if self.train:
            if random.random() < 0.3:
                s = random.uniform(0.5, 1.0)
                size = (max(64, int(rgb.shape[1] * s)), max(64, int(rgb.shape[0] * s)))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
            if random.random() < 0.5:
                rgb = jpeg(rgb, random.randint(60, 100))
            if random.random() < 0.5:
                rgb, m = rgb[:, ::-1].copy(), m[:, ::-1].copy()
        elif self.jpeg_q:
            rgb = jpeg(rgb, self.jpeg_q)
        return to_input(rgb), to_target(m), torch.tensor(r["label"], dtype=torch.float32)

workers = min(8, os.cpu_count() or 2)
train_dl = DataLoader(Pairs(train_df, True), BATCH_SIZE, shuffle=True, num_workers=workers,
                      pin_memory=True, drop_last=True, persistent_workers=True)
calib_dl = DataLoader(Pairs(calib_df, False), BATCH_SIZE, num_workers=workers)
""")

nb.md(r"""
## 4. Model

A U-Net: EfficientNet-B0 features (pretrained on ImageNet) and a light decoder that upsamples back
to full size. Only standard layers are used so that OpenCV can run the exported file.
""")

nb.code(r"""
class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(torch.cat([x, skip], 1))

class SpliceUNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model("efficientnet_b0", features_only=True, pretrained=pretrained)
        c = self.encoder.feature_info.channels()          # [16, 24, 40, 112, 320]
        self.up4 = Up(c[4], c[3], 128)
        self.up3 = Up(128, c[2], 64)
        self.up2 = Up(64, c[1], 48)
        self.up1 = Up(48, c[0], 32)
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1))
    def forward(self, x):
        f = self.encoder(x)
        y = self.up4(f[4], f[3]); y = self.up3(y, f[2]); y = self.up2(y, f[1]); y = self.up1(y, f[0])
        y = F.interpolate(y, scale_factor=2.0, mode="nearest")
        return self.head(y)

model = SpliceUNet().to(DEVICE)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
""")

nb.md("## 5. Train")

nb.code(r"""
def image_scores(prob):                       # (B, 1, H, W) -> (B,)
    flat = prob.flatten(1)
    k = max(1, int(flat.shape[1] * TOP_FRACTION))
    return flat.topk(k, dim=1).values.mean(1)

def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3)); total = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    has = (target.sum((1, 2, 3)) > 0).float()     # dice only where something was edited
    d = 1 - (2 * inter + 1) / (total + 1)
    return (d * has).sum() / has.sum().clamp(min=1)

bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0, device=DEVICE))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl), pct_start=0.1)
scaler = torch.cuda.amp.GradScaler()

@torch.no_grad()
def evaluate(dl):
    model.eval(); scores, labels, f1s = [], [], []
    for x, m, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            prob = torch.sigmoid(model(x.to(DEVICE)).float())
        scores.append(image_scores(prob).cpu()); labels.append(y)
        pred = (prob > 0.5).float(); m = m.to(DEVICE)
        for i in range(len(y)):
            if y[i] == 1:
                tp = (pred[i] * m[i]).sum(); f1s.append(float(2 * tp / (pred[i].sum() + m[i].sum() + 1e-6)))
    s, l = torch.cat(scores).numpy(), torch.cat(labels).numpy()
    return roc_auc_score(l, s), float(np.mean(f1s)) if f1s else 0.0

best, best_state = -1, None
for epoch in range(EPOCHS):
    model.train(); t0 = time.time(); total = 0.0
    for step, (x, m, _) in enumerate(train_dl):
        x, m = x.to(DEVICE, non_blocking=True), m.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        loss = bce(logits, m) + dice_loss(logits, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        total += loss.item()
    auc, f1 = evaluate(calib_dl)
    print(f"epoch {epoch + 1}: loss {total / len(train_dl):.4f} | calib image AUC {auc:.4f} pixel F1 {f1:.4f} | {time.time() - t0:.0f}s")
    if auc + f1 > best:
        best, best_state = auc + f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
""")

nb.md(r"""
## 6. Evaluate

Thresholds are picked on the calibration split; the numbers below come from the untouched test split.
""")

nb.code(r"""
@torch.no_grad()
def collect(frame, jpeg_q=None):
    dl = DataLoader(Pairs(frame, False, jpeg_q), BATCH_SIZE, num_workers=workers)
    model.eval(); S, L, P, M = [], [], [], []
    for x, m, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            prob = torch.sigmoid(model(x.to(DEVICE)).float()).cpu()
        S.append(image_scores(prob)); L.append(y)
        for i in range(len(y)):
            if y[i] == 1:
                P.append(F.avg_pool2d(prob[i:i + 1], 4)[0, 0].numpy()); M.append(F.avg_pool2d(m[i:i + 1], 4)[0, 0].numpy() > 0.5)
    return torch.cat(S).numpy(), torch.cat(L).numpy(), P, M

s_cal, y_cal, P_cal, M_cal = collect(calib_df)
grid = np.linspace(0.05, 0.95, 91)
bal = [(recall_score(y_cal, s_cal > t) + recall_score(1 - y_cal, s_cal <= t)) / 2 for t in grid]
IMAGE_THRESHOLD = float(grid[int(np.argmax(bal))])
def mean_f1(P, M, t):
    return float(np.mean([2 * (p > t)[m].sum() / ((p > t).sum() + m.sum() + 1e-6) for p, m in zip(P, M)]))
PIXEL_THRESHOLD = float(max(np.linspace(0.1, 0.9, 17), key=lambda t: mean_f1(P_cal, M_cal, t)))
print("image threshold", round(IMAGE_THRESHOLD, 3), "| pixel threshold", round(PIXEL_THRESHOLD, 3))

s, y, P, M = collect(test_df)
pred = s > IMAGE_THRESHOLD
metrics = {
    "image_accuracy": float(accuracy_score(y, pred)),
    "image_auc": float(roc_auc_score(y, s)),
    "false_alarm_rate": float((pred & (y == 0)).sum() / max((y == 0).sum(), 1)),
    "detection_rate": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)),
    "pixel_f1": mean_f1(P, M, PIXEL_THRESHOLD),
    "n_test": int(len(y)),
}
s_j, y_j, _, _ = collect(test_df, jpeg_q=75)
metrics["image_accuracy_after_jpeg75"] = float(accuracy_score(y_j, s_j > IMAGE_THRESHOLD))
print(json.dumps(metrics, indent=2))
""")

nb.md("## 7. Export to ONNX and check it on OpenCV")

nb.code(r"""
out_dir = Path("/kaggle/working"); out_dir.mkdir(exist_ok=True)
onnx_path = out_dir / "splice_detector.onnx"
export_model = model.float().cpu().eval()
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
kwargs = dict(input_names=["input"], output_names=["mask"], opset_version=17)
try:
    torch.onnx.export(export_model, dummy, str(onnx_path), dynamo=False, **kwargs)
except TypeError:
    torch.onnx.export(export_model, dummy, str(onnx_path), **kwargs)

net = cv2.dnn.readNetFromONNX(str(onnx_path))
sample = Pairs(test_df.head(3), False)
diffs = []
for i in range(len(sample)):
    x = sample[i][0][None]
    with torch.no_grad():
        ref = export_model(x).numpy()
    net.setInput(x.numpy()); got = net.forward()
    diffs.append(float(np.abs(ref - got).max()))
print("cv2", cv2.__version__, "| max difference PyTorch vs OpenCV:", max(diffs))
assert max(diffs) < 1e-2, "OpenCV output differs from PyTorch: do not use this file"
print(f"model size: {onnx_path.stat().st_size / 1e6:.1f} MB")

meta = {
    "name": "Splice detector (U-Net, EfficientNet-B0)",
    "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "input_size": IMG_SIZE, "mean": MEAN.tolist(), "std": STD.tolist(), "output": "logit",
    "pixel_threshold": round(PIXEL_THRESHOLD, 4), "image_threshold": round(IMAGE_THRESHOLD, 4),
    "top_fraction": TOP_FRACTION,
    "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
    "dataset": DATASET_NAME,
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(out_dir / "splice_detector.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print("\nDone. Download splice_detector.onnx and splice_detector.json from the Output tab.")
""")

nb.md(r"""
## 8. Put the model on the website

Copy `splice_detector.onnx` and `splice_detector.json` into the project's `models/` folder, commit and
push. `/api/health` then shows `"splice_model": {"installed": true, ...}` and photo reports gain a
**Pasted-in regions** finding with a heatmap.

**Check the numbers first:** `image_accuracy` 0.8+ and `false_alarm_rate` under ~0.15 are a reasonable
bar. CASIA-trained models often over-flag real-world photos, so test a few of your own before publishing;
the website gives the model less weight when its accuracy is lower.
""")

nb.save(sys.argv[1])
