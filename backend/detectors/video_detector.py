"""Video forensics.

Checks:
  - Cuts: sudden jumps between consecutive frames. Normal in produced video,
    suspicious in footage that should be one continuous take (CCTV, bodycam,
    a phone recording).
  - Frozen frames inside motion: a repeated frame while everything around it
    moves suggests frames were duplicated to cover removed ones.
  - Cloned regions in sampled frames (the image copy-move check).
  - Encoder/editor names left in the container.
"""

import base64
import os
import tempfile

import cv2
import numpy as np
from PIL import Image

from .ai_model import predict
from .image_detector import copy_move_check
from .scoring import Finding, combine, ramp

MAX_FRAMES = 1800  # about a minute at 30 fps
SAMPLE_FRAMES = 4

EDITORS = {
    b"premiere": "Adobe Premiere", b"after effects": "Adobe After Effects",
    b"capcut": "CapCut", b"davinci": "DaVinci Resolve", b"imovie": "iMovie",
    b"final cut": "Final Cut", b"clipchamp": "Clipchamp", b"inshot": "InShot",
    b"kinemaster": "KineMaster", b"filmora": "Filmora", b"vegas": "Vegas",
    b"handbrake": "HandBrake", b"shotcut": "Shotcut", b"openshot": "OpenShot",
}


def _container_tools(data: bytes) -> tuple[list[str], bool]:
    window = (data[:400_000] + data[-400_000:]).lower()
    editors = sorted({name for key, name in EDITORS.items() if key in window})
    reencoded = b"lavf" in window or b"lavc" in window  # FFmpeg libraries
    return editors, reencoded


def analyze_video(data: bytes, ext: str = ".mp4") -> dict:
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return _analyze_path(path, data)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _analyze_path(path: str, data: bytes) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not decode this video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    limit = min(total, MAX_FRAMES) if total > 0 else MAX_FRAMES
    sample_at = set(np.linspace(0, max(limit - 1, 0), SAMPLE_FRAMES).astype(int).tolist())

    diffs, samples, thumbs = [], [], []
    prev = None
    i = 0
    while i < limit:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, max(1, int(160 * frame.shape[0] / frame.shape[1]))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(gray - prev))))
        prev = gray
        if i in sample_at:
            samples.append(frame)
            thumbs.append(cv2.resize(frame, (240, max(1, int(240 * frame.shape[0] / frame.shape[1])))))
        i += 1
    cap.release()

    analysed = i
    if analysed < 2:
        raise ValueError("The video has too few readable frames to analyse.")
    fps_eff = fps if fps > 0 else 30.0
    d = np.array(diffs)

    # Cuts: a frame difference far above the local level.
    pad = 7
    padded = np.pad(d, pad, mode="edge")
    local = np.array([np.median(padded[k:k + 2 * pad + 1]) for k in range(len(d))])
    cut_idx = np.where((d > 20) & (d > 3.5 * (local + 1.0)))[0]
    cut_times = [round((k + 1) / fps_eff, 2) for k in cut_idx]

    # Frozen frames amid motion.
    frozen = int(np.sum((d < 0.2) & (local > 3.0)))

    findings = [
        Finding(
            "cuts", "Scene cuts / splices", f"{len(cut_idx)} found"
            + (f" at {', '.join(f'{t}s' for t in cut_times[:6])}" if cut_times else ""),
            ramp(len(cut_idx), 0, 2), 0.6,
            "Abrupt changes between consecutive frames. For footage that should be a "
            "single continuous recording, each cut may mark removed or inserted material.",
        ),
        Finding(
            "frozen", "Duplicated frames during motion", f"{frozen} frames",
            ramp(frozen, 1, 6), 0.5,
            "A frame identical to the previous one while the scene is moving can mean "
            "frames were duplicated to fill a gap left by removed footage.",
        ),
    ]

    best_clone, clone_map = None, ""
    for frame in samples:
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        f, vis = copy_move_check(rgb)
        if best_clone is None or f.suspicion > best_clone.suspicion:
            best_clone, clone_map = f, vis
    if best_clone is not None:
        best_clone.label = "Cloned regions in sampled frames"
        findings.append(best_clone)

    probs = [p for p in (predict(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), crops=2) for f in samples)
             if p is not None]
    if probs:
        p = float(np.mean(probs))
        findings.append(Finding(
            "ai_model", "AI-generated frames (trained model)",
            f"{p * 100:.0f}% likely AI-generated (average of {len(probs)} frames)",
            ramp(p, 0.5, 0.9), 0.7,
            "The image model was run on sampled frames. It was trained on still images, "
            "and video compression weakens the traces it looks for, so treat this as a "
            "hint rather than a verdict.",
        ))

    editors, reencoded = _container_tools(data)
    if editors:
        findings.append(Finding(
            "editing_software", "Editing software", ", ".join(editors), 0.7, 0.55,
            "The file names video-editing software. Editing is not proof of tampering, "
            "but original evidence footage should not have passed through an editor.",
        ))
    elif reencoded:
        findings.append(Finding(
            "reencoded", "Re-encoded", "FFmpeg (Lavf) signature", 0.3, 0.3,
            "The file was written by FFmpeg, so it is not the camera's original file. "
            "Messaging apps and converters also do this.",
        ))

    result = combine(findings)

    strip = ""
    if thumbs:
        h = min(t.shape[0] for t in thumbs)
        row = np.hstack([t[:h] for t in thumbs])
        ok, buf = cv2.imencode(".jpg", row, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            strip = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    step = max(1, len(d) // 300)
    result.update({
        "kind": "video",
        "properties": {
            "width": width, "height": height, "fps": round(fps, 2),
            "frames": total, "frames_analysed": analysed,
            "duration_s": round(total / fps_eff, 2) if total else round(analysed / fps_eff, 2),
        },
        "visuals": {k: v for k, v in (("frames", strip), ("copy_move_map", clone_map)) if v},
        "timeline": {
            "label": "Change between consecutive frames",
            "seconds_per_point": round(step / fps_eff, 4),
            "values": [round(float(v), 2) for v in d[::step]],
            "events": cut_times,
        },
    })
    return result
