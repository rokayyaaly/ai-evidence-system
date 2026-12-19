"""Builds training/ai_detector_kaggle.ipynb from the cells below."""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md(r"""
# AI-generated image detector: training notebook (Kaggle)

Trains a small image classifier (EfficientNet-B0, about 16 MB) to tell **real photos** from
**AI-generated images**, then exports it to **ONNX**. The website runs it with OpenCV, which it
already uses, so the model adds only its own 16 MB to the Vercel deployment (limit 250 MB).

**Before you start (Kaggle sidebar, Settings):**
1. **Accelerator:** GPU (T4 x2 or P100).
2. **Internet:** On (needed to install `onnx` and download pretrained weights).
3. **Add Input:** add a dataset with real and AI-generated images (see the next cell).

**Output:** `ai_detector.onnx` (~16 MB) and `ai_detector.json` in `/kaggle/working`. Download both from the
**Output** tab and put them in the project's `models/` folder.

Runtime: roughly 30–90 minutes on a T4, depending on the dataset size and `EPOCHS`.
""")

md(r"""
## 1. Choose your data

Any dataset with real and AI-generated images works. The more **varied** it is (many generators:
Stable Diffusion, Midjourney, DALL·E, Flux…, many kinds of real photos), the better the model will
work on real uploads. Search Kaggle datasets for *"AI vs human generated images"* or
*"real vs AI generated images"*.

Two ways to tell the notebook which image is which:

* **Folders (default):** the label is read from folder names in each image's path. A folder named
  like `real`, `human`, `authentic` means real; `fake`, `ai`, `generated`, `synthetic` means
  AI-generated. Check the counts printed below.
* **CSV:** set `CSV_PATH` to a file with an image-path column and a label column.

Avoid **CIFAKE** (32×32 pixels): images that small teach the model nothing useful about full-size
uploads.

**Add everyday real photos.** Most AI-vs-real datasets use polished stock photos as "real", so a model
trained only on them flags ordinary phone photos. Add a dataset of everyday photos, such as **COCO 2017**
or **Flickr30k** (search Kaggle for those names), and list its folder in `EXTRA_REAL_DIRS`: every image
under it counts as real, whatever its folder names are.

**Test on your own photos (strongly recommended).** Make a small Kaggle dataset with two folders,
`real/` (20+ of your own phone photos, including some sent through WhatsApp) and `ai/` (20+ images you
made with current generators), add it as an input and set `FIELD_TEST_DIR`. Those images are never used
for training; the notebook reports the model's accuracy on them, which is the best guide to how it
will do on real uploads.
""")

code(r"""
# ---- settings: edit these ------------------------------------------------
DATA_ROOT = "/kaggle/input"          # searched recursively for images
DATASET_NAME = "describe your dataset here"  # shown to users in the report

# CSV mode (leave CSV_PATH = None for folder mode)
CSV_PATH = None                      # e.g. "/kaggle/input/xyz/train.csv"
CSV_PATH_COL = "file_name"           # column with image paths (relative to CSV_IMAGE_ROOT)
CSV_LABEL_COL = "label"              # column with the label
CSV_AI_VALUE = 1                     # value in CSV_LABEL_COL that means AI-generated
CSV_IMAGE_ROOT = None                # folder the paths are relative to (default: CSV folder)

# folder mode keywords (lower case, matched against whole folder names)
REAL_WORDS = {"real", "human", "authentic", "original", "nature", "photo", "photos", "0_real"}
AI_WORDS = {"fake", "ai", "ai_generated", "aigenerated", "generated", "synthetic", "1_fake"}

# whole folders whose images are all real / all AI-generated, whatever their folder names
EXTRA_REAL_DIRS = []                 # e.g. ["/kaggle/input/coco-2017-dataset"]
EXTRA_AI_DIRS = []

# your own test images: a folder with real/ and ai/ subfolders (never used for training)
FIELD_TEST_DIR = None                # e.g. "/kaggle/input/my-field-test"

MAX_IMAGES_PER_CLASS = 40_000        # cap so training fits in a Kaggle session
SOCIAL_AUG_PROB = 0.5                # share of training images passed through a WhatsApp-like resize + JPEG
EPOCHS = 6
BATCH_SIZE = 64
LR = 3e-4
IMG_SIZE = 224                       # must stay 224 unless you also change the website settings
SEED = 42
# ---------------------------------------------------------------------------
""")

code(r"""
!pip install -q timm onnx "opencv-python-headless>=4.10"
""")

code(r"""
import io, json, os, random, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 80_000_000
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| torch", torch.__version__, "| timm", timm.__version__)
assert DEVICE == "cuda", "Turn on a GPU accelerator in the notebook settings."
""")

md("## 2. Find and label the images")

code(r"""
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def under(p: Path, dirs):
    return any(Path(d) in p.parents for d in dirs)

def source_of(p: Path):
    try:
        return p.relative_to(DATA_ROOT).parts[0]       # the Kaggle dataset the image came from
    except ValueError:
        return "?"

def label_from_path(p: Path):
    if under(p, EXTRA_REAL_DIRS):
        return 0
    if under(p, EXTRA_AI_DIRS):
        return 1
    parts = [x.lower() for x in p.parts[:-1]]
    for part in reversed(parts):            # nearest folder wins
        if part in AI_WORDS:
            return 1
        if part in REAL_WORDS:
            return 0
    return None

if CSV_PATH:
    df = pd.read_csv(CSV_PATH)
    root = Path(CSV_IMAGE_ROOT or Path(CSV_PATH).parent)
    df = pd.DataFrame({
        "path": [str(root / p) for p in df[CSV_PATH_COL]],
        "label": (df[CSV_LABEL_COL] == CSV_AI_VALUE).astype(int),
    })
else:
    rows, unlabeled = [], 0
    for p in Path(DATA_ROOT).rglob("*"):
        if p.suffix.lower() in EXTS:
            if FIELD_TEST_DIR and under(p, [FIELD_TEST_DIR]):
                continue                       # kept apart for the field test
            y = label_from_path(p)
            if y is None:
                unlabeled += 1
            else:
                rows.append((str(p), y))
    df = pd.DataFrame(rows, columns=["path", "label"])
    print(f"images without a recognised real/AI folder: {unlabeled}")

df["source"] = [source_of(Path(p)) for p in df["path"]]
print("\nimages per dataset and class:")
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "AI"}))

df = df[df["path"].map(os.path.exists)].drop_duplicates("path")
print(df["label"].value_counts().rename({0: "real", 1: "AI"}))
assert df["label"].nunique() == 2, "Need both real and AI images: check DATA_ROOT, the keywords or the CSV settings."

for y, name in [(0, "real"), (1, "AI")]:
    print(f"\nexample {name} paths:")
    for p in df[df.label == y].sample(min(3, (df.label == y).sum()), random_state=SEED).path:
        print("  ", p)
""")

code(r"""
# Balance and cap the classes, sharing each class's quota fairly between datasets so one big
# dataset can't dominate; then split: train / calibration (picks the threshold) / test (final score)
if "source" not in df:
    df["source"] = "csv"

def fair_sample(g, cap):
    sizes = g.groupby("source").size().sort_values()
    take, left = {}, cap
    for i, (src, n) in enumerate(sizes.items()):
        take[src] = min(n, left // (len(sizes) - i))
        left -= take[src]
    return pd.concat([g[g.source == s].sample(k, random_state=SEED) for s, k in take.items()])

per_class = min(MAX_IMAGES_PER_CLASS, df.label.value_counts().min())
df = pd.concat([fair_sample(g, per_class) for _, g in df.groupby("label")]).reset_index(drop=True)
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "AI"}))
train_df, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
calib_df, test_df = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
print(f"train {len(train_df)}  calibration {len(calib_df)}  test {len(test_df)}")
""")

code(r"""
# Quick look: do the labels look right?
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for row, (y, name) in enumerate([(0, "real"), (1, "AI")]):
    for ax, p in zip(axes[row], train_df[train_df.label == y].sample(6, random_state=SEED).path):
        ax.imshow(Image.open(p).convert("RGB")); ax.set_title(name); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Data pipeline

The website looks at **crops at the image's own resolution** (resizing wipes out the faint
patterns image generators leave), so training does the same. Both classes are randomly re-saved as
JPEG and sometimes downscaled: otherwise the model can "cheat" by learning that, say, AI images are
PNGs and real ones are JPEGs, and then fail on real uploads.

Half of the training images also go through a **"social media" pass** like WhatsApp, Instagram or a
screenshot would do: shrink the long side to 1080–2048 px, sometimes blur a little, then JPEG at quality
50–90, sometimes twice. That is what most uploaded photos have been through.
""")

code(r"""
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

def ensure_min_side(img, size=IMG_SIZE):
    w, h = img.size
    if min(w, h) < size:
        s = size / min(w, h)
        img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    return img

def jpeg(img, q):
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("RGB")

def to_tensor(img):
    a = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())

def social(img, long_side=None, q=None, double=None):
    # what messaging apps do to a photo: downscale + (re)compress
    long_side = long_side or random.choice([1080, 1280, 1600, 1600, 2048])
    if max(img.size) > long_side:
        s = long_side / max(img.size)
        img = img.resize((max(32, round(img.width * s)), max(32, round(img.height * s))), Image.BILINEAR)
    if q is None and random.random() < 0.2:
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.8)))
    img = jpeg(img, q or random.randint(50, 90))
    if double if double is not None else random.random() < 0.3:
        img = jpeg(img, random.randint(60, 90) if q is None else q)
    return img

def train_transform(img):
    if random.random() < SOCIAL_AUG_PROB:
        return finish_crop(social(img))
    if random.random() < 0.3:                       # uploads are often downscaled
        s = random.uniform(0.5, 1.0)
        img = img.resize((max(32, int(img.width * s)), max(32, int(img.height * s))), Image.BICUBIC)
    if random.random() < 0.7:                       # ...and re-compressed
        img = jpeg(img, random.randint(60, 100))
    return finish_crop(img)

def finish_crop(img):
    img = ensure_min_side(img)
    x = random.randint(0, img.width - IMG_SIZE); y = random.randint(0, img.height - IMG_SIZE)
    img = img.crop((x, y, x + IMG_SIZE, y + IMG_SIZE))
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return to_tensor(img)

def center_crop(img):
    img = ensure_min_side(img)
    x = (img.width - IMG_SIZE) // 2; y = (img.height - IMG_SIZE) // 2
    return img.crop((x, y, x + IMG_SIZE, y + IMG_SIZE))

def five_crops(img):
    # identical to the website: centre + four corners
    img = ensure_min_side(img)
    w, h, s = img.width, img.height, IMG_SIZE
    spots = [((w - s) // 2, (h - s) // 2), (0, 0), (w - s, 0), (0, h - s), (w - s, h - s)]
    return torch.stack([to_tensor(img.crop((x, y, x + s, y + s))) for x, y in spots])

class Images(Dataset):
    def __init__(self, frame, mode):
        self.paths, self.labels, self.mode = frame.path.tolist(), frame.label.tolist(), mode
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        if self.mode == "train":
            x = train_transform(img)
        elif self.mode == "center":
            x = to_tensor(center_crop(img))
        elif self.mode == "five_jpeg75":
            x = five_crops(jpeg(img, 75))
        elif self.mode == "five_social":
            x = five_crops(social(img, long_side=1600, q=70, double=False))
        else:
            x = five_crops(img)
        return x, torch.tensor(self.labels[i], dtype=torch.float32)

workers = min(8, os.cpu_count() or 2)
train_dl = DataLoader(Images(train_df, "train"), BATCH_SIZE, shuffle=True, num_workers=workers,
                      pin_memory=True, drop_last=True, persistent_workers=True)
calib_center_dl = DataLoader(Images(calib_df, "center"), BATCH_SIZE * 2, num_workers=workers)
""")

md("## 4. Train")

code(r"""
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl), pct_start=0.1)
loss_fn = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

@torch.no_grad()
def predict_center(dl):
    model.eval(); ps, ys = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(torch.sigmoid(model(x.to(DEVICE, non_blocking=True)).float().squeeze(1)).cpu())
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
        if step % 200 == 0:
            print(f"  epoch {epoch + 1} step {step}/{len(train_dl)} loss {loss.item():.4f}")
    p, y = predict_center(calib_center_dl)
    auc = roc_auc_score(y, p); acc = accuracy_score(y, p > 0.5)
    print(f"epoch {epoch + 1}: train loss {total / len(train_dl):.4f} | calib AUC {auc:.4f} acc {acc:.4f} | {time.time() - t0:.0f}s")
    if auc > best_auc:
        best_auc, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
print("best calibration AUC:", round(best_auc, 4))
""")

md(r"""
## 5. Evaluate exactly like the website

The website averages 5 crops per image. The threshold is chosen on the **calibration** split and
the final numbers come from the untouched **test** split, so they are an honest estimate.
""")

code(r"""
@torch.no_grad()
def predict_five(frame, mode="five"):
    dl = DataLoader(Images(frame, mode), 32, num_workers=workers)
    model.eval(); ps, ys = [], []
    for x, y in dl:
        b, n = x.shape[:2]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x.view(b * n, *x.shape[2:]).to(DEVICE)).float().view(b, n)
        ps.append(torch.sigmoid(logits).mean(1).cpu()); ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()

p_cal, y_cal = predict_five(calib_df)
grid = np.linspace(0.05, 0.95, 91)
bal = [(recall_score(y_cal, p_cal > t) + recall_score(1 - y_cal, p_cal <= t)) / 2 for t in grid]
THRESHOLD = float(grid[int(np.argmax(bal))])
print("chosen threshold:", round(THRESHOLD, 3))

p_test, y_test = predict_five(test_df)
pred = p_test > THRESHOLD
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "auc": float(roc_auc_score(y_test, p_test)),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "f1": float(f1_score(y_test, pred)),
    "false_alarm_rate": float(((pred == 1) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1)),
    "n_test": int(len(y_test)),
}
p_j, y_j = predict_five(test_df, "five_jpeg75")
metrics["accuracy_after_jpeg75"] = float(accuracy_score(y_j, p_j > THRESHOLD))
p_s, y_s = predict_five(test_df, "five_social")
metrics["accuracy_after_social"] = float(accuracy_score(y_s, p_s > THRESHOLD))   # 1600 px + JPEG 70, like WhatsApp

print(json.dumps(metrics, indent=2))
print("confusion matrix [[real->real, real->AI], [AI->real, AI->AI]]:")
print(confusion_matrix(y_test, pred))
""")

md(r"""
## 5b. Field test on your own images

The test split comes from the same datasets as the training data, so it flatters the model. Your own
photos are the honest test. Set `FIELD_TEST_DIR` (a folder with `real/` and `ai/` subfolders) to run it.
""")

code(r"""
if FIELD_TEST_DIR:
    rows = []
    for p in Path(FIELD_TEST_DIR).rglob("*"):
        if p.suffix.lower() in EXTS:
            names = {x.lower() for x in p.parts[:-1]}
            y = 1 if names & (AI_WORDS | {"ai"}) else 0 if names & (REAL_WORDS | {"real"}) else None
            if y is not None:
                rows.append((str(p), y))
    field_df = pd.DataFrame(rows, columns=["path", "label"])
    print(field_df.label.value_counts().rename({0: "real", 1: "AI"}))
    p_f, y_f = predict_five(field_df)
    field_df["p_ai"] = p_f
    metrics["field_accuracy"] = float(accuracy_score(y_f, p_f > THRESHOLD))
    metrics["field_false_alarm_rate"] = float(((p_f > THRESHOLD) & (y_f == 0)).sum() / max((y_f == 0).sum(), 1))
    metrics["n_field"] = int(len(y_f))
    print(f"field accuracy {metrics['field_accuracy']:.3f} | real photos flagged as AI {metrics['field_false_alarm_rate']:.3f}")
    wrong = field_df[(field_df.p_ai > THRESHOLD) != (field_df.label == 1)]
    print(f"\n{len(wrong)} mistakes:")
    print(wrong.sort_values("p_ai").to_string(index=False))
else:
    print("No FIELD_TEST_DIR set: skipping. Strongly recommended before publishing the model.")
""")

md(r"""
## 6. Export to ONNX and check it on OpenCV

The website runs the model with **OpenCV's built-in network module** (`cv2.dnn`), not PyTorch or
onnxruntime: that keeps the Vercel deployment small (no extra packages). The check below runs the
exported file through `cv2.dnn` exactly like the website and compares it with PyTorch.
""")

code(r"""
out_dir = Path("/kaggle/working"); out_dir.mkdir(exist_ok=True)
onnx_path = out_dir / "ai_detector.onnx"

export_model = model.float().cpu().eval()
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
# fixed shape (1, 3, 224, 224): the website feeds one crop at a time
kwargs = dict(input_names=["input"], output_names=["logit"], opset_version=17)
try:
    torch.onnx.export(export_model, dummy, str(onnx_path), dynamo=False, **kwargs)
except TypeError:  # older PyTorch without the dynamo switch
    torch.onnx.export(export_model, dummy, str(onnx_path), **kwargs)

import cv2
net = cv2.dnn.readNetFromONNX(str(onnx_path))
sample = Images(test_df.head(8), "center")
check = torch.stack([sample[i][0] for i in range(len(sample))])
with torch.no_grad():
    ref = export_model(check).numpy().ravel()
got = []
for x in check.numpy():
    net.setInput(x[None]); got.append(float(net.forward().ravel()[0]))
got = np.array(got)
print("cv2", cv2.__version__, "| max difference PyTorch vs OpenCV:", float(np.abs(ref - got).max()))
assert np.allclose(ref, got, atol=1e-3), "OpenCV output differs from PyTorch: do not use this file"
print(f"model size: {onnx_path.stat().st_size / 1e6:.1f} MB")
""")

code(r"""
meta = {
    "name": "AI image detector (EfficientNet-B0)",
    "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "architecture": "efficientnet_b0",
    "input_size": IMG_SIZE,
    "mean": MEAN.tolist(),
    "std": STD.tolist(),
    "output": "logit",
    "threshold": round(THRESHOLD, 4),
    "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
    "dataset": DATASET_NAME,
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(out_dir / "ai_detector.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print("\nDone. Download ai_detector.onnx and ai_detector.json from the Output tab.")
""")

md(r"""
## 7. Put the model on the website

1. In the Kaggle **Output** tab, download `ai_detector.onnx` and `ai_detector.json`.
2. Copy both into the project's `models/` folder (next to `models/README.md`).
3. Commit and push. Vercel redeploys, and `/api/health` shows `"ai_model": {"installed": true, ...}`.

**Check the numbers first.** If `accuracy` is below ~0.85 or `false_alarm_rate` is above ~0.1, the
model will mislabel many real photos: get more varied data or train longer before publishing it.
Watch `accuracy_after_social` and, above all, `field_accuracy`: the website uses `field_accuracy` (when
present) to decide how much weight the model gets, because it reflects real uploads best.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("cells:", len(cells))
