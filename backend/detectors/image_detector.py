import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import PIL.ExifTags
import io
import cv2


def ela_score(image, quality=90):

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    compressed = Image.open(buffer)

    diff = ImageChops.difference(image, compressed)
    arr = np.array(diff).astype(np.float32)

    return float(np.mean(arr) + np.std(arr))


def noise_score(image):

    img = np.array(image).astype(np.float32)
    blur = cv2.GaussianBlur(img, (3, 3), 0)

    noise = np.abs(img - blur)

    return float(np.mean(noise))


def luminance_score(image):

    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)

    return float(np.mean(np.abs(edges)))


def metadata_check(image):

    try:
        exif = image._getexif()
        if not exif:
            return "No EXIF"

        for tag, value in exif.items():
            decoded = PIL.ExifTags.TAGS.get(tag, tag)

            if isinstance(value, str):
                if any(x in value.lower() for x in ["photoshop", "adobe", "gimp"]):
                    return "Edited Software Detected"

        return "Clean Metadata"

    except:
        return "No EXIF"


def analyze_image(image_path):

    image = Image.open(image_path).convert("RGB")

    ela = ela_score(image)
    noise = noise_score(image)
    lum = luminance_score(image)
    meta = metadata_check(image)

    total_score = ela + noise + lum

    if total_score > 50:
        result = "⚠️ Possibly Tampered"
    else:
        result = "✅ Likely Authentic"

    return {
        "ela_score": ela,
        "noise_score": noise,
        "luminance_score": lum,
        "metadata": meta,
        "final_score": total_score,
        "result": result
    }