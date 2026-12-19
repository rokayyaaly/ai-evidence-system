"""Work out what a file is from its bytes, not from its name."""

from dataclasses import dataclass


@dataclass
class FileKind:
    kind: str  # "image", "video", "audio" or "unknown"
    format: str
    ext: str


def sniff(head: bytes) -> FileKind:
    h = head[:64]

    if h.startswith(b"\xff\xd8\xff"):
        return FileKind("image", "JPEG", ".jpg")
    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return FileKind("image", "PNG", ".png")
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return FileKind("image", "GIF", ".gif")
    if h.startswith(b"BM"):
        return FileKind("image", "BMP", ".bmp")
    if h[:4] in (b"II*\x00", b"MM\x00*"):
        return FileKind("image", "TIFF", ".tif")

    if h.startswith(b"RIFF") and len(h) >= 12:
        sub = h[8:12]
        if sub == b"WEBP":
            return FileKind("image", "WEBP", ".webp")
        if sub == b"WAVE":
            return FileKind("audio", "WAV", ".wav")
        if sub == b"AVI ":
            return FileKind("video", "AVI", ".avi")

    if h[4:8] == b"ftyp":
        brand = h[8:12]
        if brand in (b"M4A ", b"M4B "):
            return FileKind("unknown", "M4A", ".m4a")  # not readable by our audio decoder
        if brand in (b"heic", b"heix", b"mif1", b"avif"):
            return FileKind("unknown", "HEIF", ".heic")
        if brand == b"qt  ":
            return FileKind("video", "MOV", ".mov")
        return FileKind("video", "MP4", ".mp4")
    if h.startswith(b"\x1a\x45\xdf\xa3"):
        return FileKind("video", "WEBM/MKV", ".webm")

    if h.startswith(b"ID3") or (len(h) > 1 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0):
        return FileKind("audio", "MP3", ".mp3")
    if h.startswith(b"fLaC"):
        return FileKind("audio", "FLAC", ".flac")
    if h.startswith(b"OggS"):
        return FileKind("audio", "OGG", ".ogg")

    return FileKind("unknown", "unknown", ".bin")
