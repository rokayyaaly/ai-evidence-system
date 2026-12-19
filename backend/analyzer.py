"""Send a file to the right detector based on what its bytes say it is."""

from .filetype import FileKind, sniff


class UnsupportedFile(ValueError):
    pass


def analyze_bytes(data: bytes, kind: FileKind | None = None) -> dict:
    kind = kind or sniff(data[:64])

    if kind.kind == "image":
        from .detectors.image_detector import analyze_image
        return analyze_image(data)
    if kind.kind == "video":
        from .detectors.video_detector import analyze_video
        return analyze_video(data, kind.ext)
    if kind.kind == "audio":
        from .detectors.audio_detector import analyze_audio
        return analyze_audio(data, kind.ext)

    raise UnsupportedFile(
        f"Unsupported file type ({kind.format}). Supported: JPEG, PNG, WEBP, BMP, TIFF, GIF "
        "images; MP4, MOV, AVI, WEBM video; WAV, MP3, FLAC, OGG audio."
    )
