"""Image forensics.

Checks:
  - Error level analysis (ELA): areas recompressed differently from the rest
    of the image stand out. Scored on how uneven the error is across the
    image, after allowing for texture (detailed areas always show more error).
  - Noise consistency: every camera leaves a fairly even noise pattern;
    pasted-in regions often carry different noise.
  - Copy-move: the same patch of pixels appearing twice, found by matching
    keypoints inside the image against each other.
  - Metadata: editing software, AI-generator markers (C2PA, IPTC
    "trainedAlgorithmicMedia", Stable Diffusion/ComfyUI parameters) and
    capture/modify date mismatches.
"""

import base64
import io
import re

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from .ai_model import ai_model_finding
from .c2pa_reader import read_c2pa, remote_manifest_url
from .splice_model import splice_model_finding
from .scoring import Finding, combine, ramp

Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs

MAX_ANALYSIS_PIXELS = 12_000_000
BLOCK = 16

EDITORS = [
    "photoshop", "gimp", "lightroom", "snapseed", "picsart", "canva",
    "pixelmator", "affinity", "paint.net", "facetune", "fotor", "photopea",
    "meitu", "remini",
]
AI_MARKERS = [
    "stable diffusion", "midjourney", "dall-e", "dall·e", "firefly", "comfyui",
    "novelai", "automatic1111", "invokeai", "sdxl", "imagen", "flux.1",
    "trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia",
    "ai generated", "ai-generated", "generative fill",
]


# ---------------------------------------------------------------- helpers

def _blocks(arr: np.ndarray, size: int = BLOCK) -> np.ndarray:
    """Split a 2-D array into (rows, cols, size, size) blocks, dropping edges."""
    h, w = arr.shape[0] // size * size, arr.shape[1] // size * size
    a = arr[:h, :w]
    return a.reshape(h // size, size, w // size, size).swapaxes(1, 2)


def _data_url(bgr: np.ndarray, max_w: int = 720) -> str:
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _prepare(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    px = rgb.width * rgb.height
    if px > MAX_ANALYSIS_PIXELS:
        scale = (MAX_ANALYSIS_PIXELS / px) ** 0.5
        rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)), Image.LANCZOS)
    return rgb


# ---------------------------------------------------------------- checks

# Sum of the standard IJG luminance quantization table (quality 50).
STD_LUMA_SUM = 3688


def jpeg_quality(img: Image.Image) -> int | None:
    """Estimate the JPEG quality (IJG scale) from the luminance table."""
    tables = getattr(img, "quantization", None)
    if not tables or 0 not in tables:
        return None
    scale = sum(tables[0]) / STD_LUMA_SUM * 100.0
    q = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return int(round(min(100.0, max(1.0, q))))


def ela_check(rgb: Image.Image, quality: int | None) -> tuple[Finding, str]:
    is_jpeg = quality is not None
    # Resave at the file's own quality: an untouched JPEG then changes very
    # little and evenly, while regions with a different history stand out.
    probe = min(95, max(50, quality)) if is_jpeg else 90
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=probe)
    buf.seek(0)
    resaved = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    orig = np.asarray(rgb, dtype=np.float32)

    ela = np.abs(orig - resaved).max(axis=2)
    gray = cv2.cvtColor(orig.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    texture = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

    ela_b = _blocks(ela).mean(axis=(2, 3))
    tex_b = _blocks(texture).mean(axis=(2, 3))

    # Allow for texture: compare each block with what its detail level predicts.
    ratio = (ela_b + 0.5) / (tex_b + 4.0)
    med = float(np.median(ratio)) + 1e-6
    rel = ratio / med
    unevenness = float(np.percentile(rel, 99.5))
    outlier_share = float((rel > 3.0).mean())

    # Tested on camera originals vs. spliced/recompressed copies, this global
    # number overlaps heavily between the two, so it carries little weight.
    # The heatmap, read by a person, is the useful output of ELA.
    suspicion = ramp(outlier_share, 0.10, 0.25)
    weight = 0.35 if is_jpeg else 0.2

    # Heatmap of the raw error, stretched so the brightest 0.5 % saturates.
    top = float(np.percentile(ela, 99.5)) or 1.0
    vis = np.clip(ela / top * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)

    finding = Finding(
        "ela", "Error level analysis",
        f"peak unevenness {unevenness:.1f}x, {outlier_share * 100:.1f}% outlier blocks"
        + (f" (resaved at JPEG quality {probe})" if is_jpeg else ""),
        suspicion, weight,
        "Regions that recompress differently from the rest of the image can mean "
        "they were pasted in or retouched. Bright patches in the heatmap that do not "
        "follow edges or texture are the ones to inspect."
        + ("" if is_jpeg else " Less reliable here because the file is not a JPEG."),
    )
    return finding, _data_url(heat)


NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def noise_check(rgb: Image.Image) -> Finding:
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Immerkær's fast noise estimate per 32 px block. The kernel cancels
    # smooth gradients, leaving mostly sensor noise (plus strong edges,
    # which are excluded below).
    resp = np.abs(cv2.filter2D(gray, cv2.CV_32F, NOISE_KERNEL))
    sigma = _blocks(resp, 32).mean(axis=(2, 3)) * np.sqrt(np.pi / 2) / 6.0
    mean = _blocks(gray, 32).mean(axis=(2, 3))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = _blocks(np.hypot(gx, gy), 32).mean(axis=(2, 3))

    usable = (mean > 15) & (mean < 240)  # skip clipped shadows/highlights
    if usable.sum() >= 12:
        usable &= edges <= np.percentile(edges[usable], 60)  # skip busy texture
    s, m = sigma[usable], mean[usable]
    if s.size < 8:
        return Finding("noise", "Noise consistency", "not enough usable area", 0.0, 0.0,
                       "The image is too small, too busy, or too dark/bright to judge noise.")

    if float(np.median(s)) < 0.3:
        return Finding("noise", "Noise consistency", "almost no sensor noise", 0.35, 0.4,
                       "Real photographs nearly always carry some sensor noise. A noise-free "
                       "image suggests heavy smoothing, rendering, or AI generation.")

    # Noise grows with brightness, so compare each block with the trend
    # for its brightness, in log space, using a robust spread estimate.
    logs = np.log(s + 1e-3)
    trend = np.polyval(np.polyfit(m, logs, 1), m)
    resid = logs - trend
    spread = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) + 0.05
    z = (resid - np.median(resid)) / spread
    odd_share = float((np.abs(z) > 3.5).mean())
    suspicion = ramp(odd_share, 0.03, 0.12)
    return Finding(
        "noise", "Noise consistency",
        f"{odd_share * 100:.1f}% of regions have unusual noise",
        suspicion, 0.6,
        "Pasted-in or airbrushed regions often have more or less noise than the "
        "rest of the photo. Strong textures (foliage, fabric) can also trigger this.",
    )


def copy_move_check(rgb: Image.Image) -> tuple[Finding, str]:
    label = "Copy-move (cloned regions)"
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=4000)
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kps) < 10:
        return Finding("copy_move", label, "too few features", 0.0, 0.0,
                       "Not enough distinctive detail to search for cloned regions."), ""

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    min_dist = max(30.0, 0.04 * max(gray.shape))
    pairs = []
    for m in matcher.knnMatch(desc, desc, k=6):
        p = np.array(kps[m[0].queryIdx].pt)
        # Skip the keypoint itself and its copies at other scales nearby,
        # then ratio-test the nearest far-away match against the next one.
        far = [c for c in m if np.hypot(*(np.array(kps[c.trainIdx].pt) - p)) >= min_dist]
        if not far:
            continue
        cand = far[0]
        nxt = far[1].distance if len(far) > 1 else 256.0
        if cand.distance > 40 or cand.distance > 0.75 * nxt:
            continue
        q = np.array(kps[cand.trainIdx].pt)
        if q[0] < p[0] or (q[0] == p[0] and q[1] < p[1]):
            p, q = q, p  # count A->B and B->A once
        pairs.append((p, q))

    # Group matches by displacement (8 px bins, neighbours merged) and take
    # the strongest separate peaks.
    bins: dict[tuple[int, int], list] = {}
    for p, q in pairs:
        d = np.round((q - p) / 8.0).astype(int)
        bins.setdefault((int(d[0]), int(d[1])), []).append((p, q))
    totals = {k: sum(len(bins.get((k[0] + i, k[1] + j), [])) for i in (-1, 0, 1) for j in (-1, 0, 1))
              for k in bins}
    peaks: list[tuple[int, int]] = []
    for k in sorted(totals, key=totals.get, reverse=True):
        if all(max(abs(k[0] - o[0]), abs(k[1] - o[1])) > 2 for o in peaks):
            peaks.append(k)
        if len(peaks) == 4:
            break

    def members(k):
        return [pq for i in (-1, 0, 1) for j in (-1, 0, 1) for pq in bins.get((k[0] + i, k[1] + j), [])]

    def repeating_pattern(group) -> bool:
        """True when the matches look like a repeating pattern, not a clone.

        A cloned object is compact and moved by more than its own size. In a
        row of windows or tiles the shift is one period while the matched
        points spread along the whole row, i.e. much wider than the shift.
        """
        src = np.array([p for p, _ in group])
        shift = np.linalg.norm(np.median(np.array([q - p for p, q in group]), axis=0))
        return float(src.std(axis=0).max()) > 0.5 * shift

    best, best_group, repeating = 0, [], 0
    for k in peaks:
        group = members(k)
        if repeating_pattern(group):
            repeating = max(repeating, len(group))
            continue
        if len(group) > best:
            best, best_group = len(group), group
    suspicion = ramp(best, 20, 45)

    visual = ""
    if suspicion > 0:
        canvas = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) // 2 + 40
        for p, q in best_group:
            a, b = tuple(int(v) for v in p), tuple(int(v) for v in q)
            cv2.line(canvas, a, b, (80, 200, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, a, 3, (0, 220, 120), -1)
            cv2.circle(canvas, b, 3, (60, 60, 255), -1)
        visual = _data_url(canvas)

    finding = Finding(
        "copy_move", label,
        f"{best} matching points share one shift"
        + (f" ({repeating} more in a repeating pattern, ignored)" if repeating else ""),
        suspicion, 0.85,
        "Many matching points shifted by the same amount means a region was copied "
        "elsewhere in the image, e.g. to hide or duplicate an object. Repeating "
        "patterns such as rows of windows or tiles are recognised and ignored.",
    )
    return finding, visual


VERIFY_NOTE = (
    " The manifest's signature is not verified here; check it at "
    "contentcredentials.org/verify. Credentials can be stripped, so their absence proves nothing."
)
PLAIN_ACTIONS = {"c2pa.created", "c2pa.opened", "c2pa.placed", "c2pa.published", "c2pa.converted",
                 "c2pa.transcoded", "c2pa.repackaged"}


def _mime(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def c2pa_finding(raw: bytes) -> Finding | None:
    """Decode Content Credentials (C2PA) and turn them into a finding."""
    info = read_c2pa(raw, _mime(raw))
    if info is None:
        url = remote_manifest_url(raw)
        if not url:
            return None
        return Finding(
            "c2pa_remote", "Content Credentials (online)", "manifest stored online", 0.0, 0.3,
            f"The file points to Content Credentials stored online ({url}). Open "
            "contentcredentials.org/verify and upload the file to see who made it and how it was edited.",
        )
    made_with = info.generator or (info.software[0] if info.software else None)
    who = f" by {made_with}" if made_with else ""
    status = ""
    if info.verified is True:
        status = " The signature was verified."
    elif info.verified is False:
        status = f" Signature problems: {', '.join(info.validation_errors[:3])}."
    note = status if info.verified is not None else VERIFY_NOTE
    if info.ai_generated:
        trained = any("trained" in s.lower() for s in info.source_types)
        tool = f" (tool: {made_with})" if made_with else ""
        return Finding(
            "c2pa_ai", "Content Credentials: AI content", f"{info.ai_generated}{tool}",
            1.0 if trained else 0.6, 0.95,
            "The file's signed provenance manifest (C2PA) declares that the content was "
            f"{info.ai_generated}{tool}." + note,
        )
    edits = [a.removeprefix("c2pa.").replace("_", " ") for a in info.actions if a not in PLAIN_ACTIONS]
    if edits:
        return Finding(
            "c2pa", "Content Credentials: edits recorded", ", ".join(dict.fromkeys(edits)),
            0.25, 0.4,
            f"The file's provenance manifest (C2PA) was written{who} and records these edits: "
            f"{', '.join(dict.fromkeys(edits))}. Disclosed edits are not tampering, but the "
            "original may differ from what you see." + note,
        )
    return Finding(
        "c2pa", "Content Credentials (C2PA)", f"created{who}" if who else "present", 0.0, 0.3,
        f"The file carries a provenance manifest (C2PA){who} with no recorded edits." + note,
    )


def metadata_check(img: Image.Image, raw: bytes) -> list[Finding]:
    findings = []
    texts = []

    exif = img.getexif()
    tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    try:
        tags.update({ExifTags.TAGS.get(k, k): v for k, v in exif.get_ifd(0x8769).items()})
    except Exception:
        pass
    for v in tags.values():
        if isinstance(v, bytes):
            v = v.decode("utf-8", "ignore")
        if isinstance(v, str):
            texts.append(v)
    for k, v in (img.info or {}).items():
        if isinstance(v, bytes):
            v = v.decode("utf-8", "ignore")
        if isinstance(v, str):
            texts.append(f"{k} {v}")
        if k in ("parameters", "prompt", "workflow"):
            texts.append("comfyui" if k == "workflow" else "stable diffusion")

    haystack = " ".join(texts).lower()
    raw_lower = raw[:300_000].lower()
    c2pa = b"c2pa" in raw_lower or b"jumbf" in raw_lower

    ai_hits = sorted({m for m in AI_MARKERS if m in haystack or m.encode() in raw_lower})
    credentials = c2pa_finding(raw)
    if credentials:
        findings.append(credentials)
        if credentials.id == "c2pa_ai":
            # the manifest already explains these; keep only markers found elsewhere
            ai_hits = [m for m in ai_hits if "algorithmicmedia" not in m and m != "c2pa"]
    if ai_hits:
        findings.append(Finding(
            "ai_metadata", "AI-generation markers", ", ".join(ai_hits), 1.0, 0.95,
            "The file's metadata names an AI image generator or declares the content "
            "as AI-made. Metadata can be removed, so absence proves nothing.",
        ))
    elif c2pa and not credentials:
        findings.append(Finding(
            "c2pa", "Content Credentials (C2PA)", "present", 0.2, 0.5,
            "The file carries a C2PA provenance manifest that could not be decoded here. "
            "Verify it at contentcredentials.org/verify to see its full edit history.",
        ))

    # Editors are read only from fields that name the program that wrote the
    # file; "Adobe" alone appears in nearly every XMP packet (Adobe XMP Core).
    software = str(tags.get("Software", "") or "")
    tool_fields = [software, str(tags.get("ProcessingSoftware", "") or "")]
    xmp = img.info.get("xmp") or b""
    if isinstance(xmp, str):
        xmp = xmp.encode("utf-8", "ignore")
    tool_fields += [m.decode("utf-8", "ignore") for m in re.findall(
        rb'(?:CreatorTool|softwareAgent)\s*(?:=\s*"|>)([^"<]{1,200})', xmp)]
    tools = " ".join(tool_fields).lower()
    editors = sorted({e for e in EDITORS if e in tools})
    if editors:
        findings.append(Finding(
            "editing_software", "Editing software", ", ".join(editors), 0.75, 0.6,
            "Metadata shows the file was saved by editing software. That alone is not "
            "proof of tampering (cropping or resizing also leave this trace).",
        ))

    captured = str(tags.get("DateTimeOriginal", "") or "")
    modified = str(tags.get("DateTime", "") or "")
    if captured and modified and captured[:10] != modified[:10]:
        findings.append(Finding(
            "dates", "Capture vs. modify date", f"captured {captured}, modified {modified}",
            0.5, 0.35,
            "The file was saved again on a different day from when it was taken. Photo "
            "import and geotagging tools do this too, so check the software field.",
        ))

    camera = " ".join(str(tags.get(k, "")) for k in ("Make", "Model")).strip()
    if not tags:
        findings.append(Finding(
            "metadata", "Metadata", "none", 0.3, 0.3,
            "No EXIF data. Common for screenshots, messaging apps and social media, "
            "which strip it, but also for generated or edited images.",
        ))
    else:
        findings.append(Finding(
            "metadata", "Metadata",
            ", ".join(x for x in [camera and f"camera: {camera}", software and f"software: {software}"] if x)
            or f"{len(tags)} EXIF fields",
            0.0, 0.0, "EXIF data is present; see the other checks for anything unusual.",
        ))
    return findings


# ---------------------------------------------------------------- entry point

def analyze_image(data: bytes) -> dict:
    img = Image.open(io.BytesIO(data))
    img.load()
    fmt = img.format or "unknown"
    width, height = img.size

    meta = metadata_check(img, data)
    rgb = _prepare(ImageOps.exif_transpose(img))

    quality = jpeg_quality(img) if fmt == "JPEG" else None
    ela, heatmap = ela_check(rgb, quality)
    clone, clone_map = copy_move_check(rgb)
    noise = noise_check(rgb)
    findings = [ela, noise, clone, *meta]

    model = ai_model_finding(np.asarray(rgb))
    if model is not None:
        findings.append(model)

    splice_map = ""
    splice = splice_model_finding(np.asarray(rgb))
    if splice is not None:
        findings.append(splice[0])
        splice_map = splice[1]

    # Neither of these is strong alone, but together they are typical of
    # AI-generated or rendered images. Without a trained model this can
    # only raise the result to "needs review", never prove anything.
    no_noise = noise.value == "almost no sensor noise"
    no_metadata = any(f.id == "metadata" and f.value == "none" for f in meta)
    if no_noise and no_metadata and model is None:
        findings.append(Finding(
            "synthetic_hint", "Possible AI-generated or rendered image",
            "no sensor noise and no camera metadata", 0.6, 0.4,
            "Camera photos carry sensor noise and usually camera details. This image has "
            "neither, which is common for AI-generated, rendered or heavily processed "
            "images. It can also happen with screenshots or graphics, so treat it as a "
            "reason to look closer, not as proof.",
        ))

    result = combine(findings)
    result.update({
        "kind": "image",
        "properties": {"format": fmt, "width": width, "height": height, "mode": img.mode,
                       "jpeg_quality": quality},
        "visuals": {k: v for k, v in (("ela_heatmap", heatmap), ("copy_move_map", clone_map),
                                      ("splice_heatmap", splice_map)) if v},
    })
    return result
