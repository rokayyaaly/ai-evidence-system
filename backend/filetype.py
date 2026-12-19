"""Work out what a file is from its bytes, not from its name."""

from dataclasses import dataclass


@dataclass
class FileKind:
    kind: str  # "image", "video", "audio" or "unknown"
    format: str
    ext: str


def _mp4_tracks(data: bytes) -> set[bytes]:
    """Handler types of the tracks in an MP4/MOV/M4A file (b"vide", b"soun"...).

    Each track's "hdlr" box is: size, b"hdlr", version/flags (4), pre-defined
    (4), then the 4-byte handler type.
    """
    found, i = set(), data.find(b"hdlr")
    while i != -1 and len(found) < 8:
        found.add(data[i + 12:i + 16])
        i = data.find(b"hdlr", i + 4)
    return found


def sniff(data: bytes) -> FileKind:
    """Identify a file from its bytes. Pass the whole file when possible: for
    MP4-family files the track list (which may sit at the end) decides whether
    it is a video or an audio-only file such as a voice note."""
    h = data[:64]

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
        if brand in (b"heic", b"heix", b"mif1", b"avif"):
            return FileKind("unknown", "HEIF", ".heic")
        tracks = _mp4_tracks(data)
        audio_only = brand in (b"M4A ", b"M4B ", b"M4P ") or (b"soun" in tracks and b"vide" not in tracks)
        if audio_only:
            # AAC audio. The website converts it to WAV in the browser first,
            # because decoding AAC on the server needs ~100 MB of extra libraries.
            return FileKind("audio", "M4A", ".m4a")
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
