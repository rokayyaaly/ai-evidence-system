"""Generate the website's demo images and sample evidence files.

Photos come from Lorem Picsum (Unsplash licence: free to use, no
attribution required). The forgeries are made here, and every "result"
image is real output of the detectors.

    python scripts/make_showcase.py

Writes to frontend/public/samples/ and frontend/public/showcase/.
"""

import base64
import io
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.analyzer import analyze_bytes  # noqa: E402

SAMPLES = ROOT / "frontend" / "public" / "samples"
SHOWCASE = ROOT / "frontend" / "public" / "showcase"
rng = np.random.default_rng(7)



PICSUM = "https://picsum.photos/id/{id}/{w}/{h}"  # Unsplash photos, free to use


def fetch(photo_id: int, w: int, h: int) -> np.ndarray:
    req = urllib.request.Request(PICSUM.format(id=photo_id, w=w, h=h),
                                 headers={"User-Agent": "showcase-builder"})
    data = urllib.request.urlopen(req, timeout=30).read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def paste_feathered(dst: np.ndarray, src: np.ndarray, box, to, feather: int = 9) -> None:
    """Copy src[box] to position `to` in dst with soft edges, like a careful forger."""
    x0, y0, x1, y1 = box
    patch = src[y0:y1, x0:x1].astype(np.float32)
    h, w = patch.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 2 - feather, h // 2 - feather // 2), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), feather / 2)[..., None]
    tx, ty = to
    region = dst[ty:ty + h, tx:tx + w].astype(np.float32)
    dst[ty:ty + h, tx:tx + w] = (patch * mask + region * (1 - mask)).astype(np.uint8)


def jpeg(bgr: np.ndarray, q: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def save_data_url(url: str, path: Path) -> None:
    path.write_bytes(base64.b64decode(url.split(",", 1)[1]))


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    SHOWCASE.mkdir(parents=True, exist_ok=True)

    original = fetch(164, 1200, 800)
    tampered = original.copy()
    # add a second boat to the open water: a classic copy-move forgery
    paste_feathered(tampered, original, (285, 565, 520, 715), (740, 590))

    (SHOWCASE / "original.jpg").write_bytes(jpeg(original, 85))
    tampered_bytes = jpeg(tampered, 88)
    (SAMPLES / "cloned-photo.jpg").write_bytes(tampered_bytes)
    (SHOWCASE / "tampered.jpg").write_bytes(tampered_bytes)

    r = analyze_bytes(tampered_bytes)
    print("photo:", r["score"], r["verdict"], [f["value"] for f in r["findings"] if f["id"] == "copy_move"])
    save_data_url(r["visuals"]["copy_move_map"], SHOWCASE / "clone-map.jpg")
    save_data_url(r["visuals"]["ela_heatmap"], SHOWCASE / "ela-heatmap.jpg")
    # card image: photo on the left, fading into the ELA heatmap on the right
    heat = cv2.imread(str(SHOWCASE / "ela-heatmap.jpg"))
    photo = cv2.resize(tampered, (heat.shape[1], heat.shape[0]), interpolation=cv2.INTER_AREA)
    ramp_x = np.clip((np.linspace(0, 1, heat.shape[1]) - 0.35) / 0.3, 0, 1)[None, :, None]
    scan = np.clip(photo * 0.35 + heat.astype(np.float32) * 1.1, 0, 255)
    blend = photo * (1 - ramp_x) + scan * ramp_x
    cv2.imwrite(str(SHOWCASE / "photo-analysis.jpg"), blend.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("original:", analyze_bytes(jpeg(original, 85))["score"])

    for pid, name in [(435, "use-journalism"), (299, "use-investigation"), (437, "use-insurance")]:
        (SHOWCASE / f"{name}.jpg").write_bytes(jpeg(fetch(pid, 800, 533), 80))

    # audio: a room recording with a pasted-in segment and inserted silence
    sr = 22050
    t = np.arange(sr * 8) / sr
    env = np.clip(np.sin(2 * np.pi * 0.6 * t), 0, 1) ** 0.5
    voice = 0.25 * env * (np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 360 * t)
                          + 0.25 * np.sin(2 * np.pi * 720 * t))
    audio = voice + rng.normal(0, 0.004, len(t))
    audio[4 * sr:6 * sr] += rng.normal(0, 0.04, 2 * sr)
    audio[int(2.2 * sr):int(2.6 * sr)] = 0
    buf = io.BytesIO()
    sf.write(buf, audio.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    (SAMPLES / "edited-recording.wav").write_bytes(buf.getvalue())
    r = analyze_bytes(buf.getvalue())
    print("audio:", r["score"], r["verdict"])
    save_data_url(r["visuals"]["spectrogram"], SHOWCASE / "spectrogram.jpg")

    # video: a slow pan across one scene, then a hard cut to another
    path = SAMPLES / "spliced-clip.mp4"
    scene_a, scene_b = fetch(1043, 1200, 800), fetch(1015, 1200, 800)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    for i in range(80):
        src = scene_a if i < 40 else scene_b
        x = 20 + i * 4
        frame = cv2.resize(src[150:150 + 495, x:x + 880], (640, 360), interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()
    r = analyze_bytes(path.read_bytes())
    print("video:", r["score"], r["verdict"], r["timeline"]["events"])
    save_data_url(r["visuals"]["frames"], SHOWCASE / "frames.jpg")


if __name__ == "__main__":
    main()
