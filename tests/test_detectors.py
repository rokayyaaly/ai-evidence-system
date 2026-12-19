from backend.analyzer import analyze_bytes
from backend.detectors.scoring import Finding, combine
from backend.filetype import sniff


def finding(result, fid):
    return next(f for f in result["findings"] if f["id"] == fid)


def test_sniff_by_content():
    assert sniff(b"\xff\xd8\xff\xe0rest").kind == "image"
    assert sniff(b"\x89PNG\r\n\x1a\nrest").format == "PNG"
    assert sniff(b"RIFF\x00\x00\x00\x00WAVEfmt ").kind == "audio"
    assert sniff(b"\x00\x00\x00\x18ftypisom").kind == "video"
    assert sniff(b"\x00\x00\x00\x18ftypM4A ").format == "M4A"
    assert sniff(b"hello").kind == "unknown"


def test_scoring_noisy_or():
    none = combine([Finding("a", "a", "", 0.0, 1.0, "")])
    assert none["score"] == 0 and none["level"] == "low"
    strong = combine([Finding("a", "a", "", 1.0, 0.9, "")])
    assert strong["level"] == "high"
    weak = combine([Finding(str(i), "", "", 0.4, 0.5, "") for i in range(3)])  # 48.8
    assert weak["level"] == "medium"


def test_untouched_photo_has_no_clone(photo_jpeg):
    r = analyze_bytes(photo_jpeg)
    assert finding(r, "copy_move")["suspicion"] == 0


def test_detects_cloned_region(cloned_jpeg):
    r = analyze_bytes(cloned_jpeg)
    assert finding(r, "copy_move")["suspicion"] > 0.5
    assert r["level"] == "high"
    assert "copy_move_map" in r["visuals"]


def test_detects_ai_generator_metadata(ai_png):
    r = analyze_bytes(ai_png)
    assert finding(r, "ai_metadata")["suspicion"] == 1.0
    assert r["level"] == "high"


def test_clean_audio_is_low(clean_wav):
    r = analyze_bytes(clean_wav)
    assert r["level"] == "low", r["findings"]
    assert r["visuals"]["spectrogram"].startswith("data:image/jpeg")


def test_edited_audio_is_flagged(edited_wav):
    r = analyze_bytes(edited_wav)
    assert finding(r, "digital_silence")["suspicion"] > 0
    assert finding(r, "noise_floor")["suspicion"] > 0
    assert r["level"] == "high"


def test_continuous_video_has_no_cuts(continuous_video):
    r = analyze_bytes(continuous_video)
    assert finding(r, "cuts")["suspicion"] == 0
    assert r["properties"]["frames_analysed"] == 100


def test_video_cut_is_found(cut_video):
    r = analyze_bytes(cut_video)
    assert finding(r, "cuts")["suspicion"] > 0
    assert r["timeline"]["events"] == [2.0]


def _mp4(brand: bytes, handlers: list[bytes]) -> bytes:
    """Minimal MP4-like bytes: an ftyp box plus one hdlr box per track."""
    out = b"\x00\x00\x00\x18ftyp" + brand + b"\x00" * 12
    for h in handlers:
        out += b"\x00\x00\x00\x21hdlr" + b"\x00" * 8 + h + b"\x00" * 13
    return out


def test_audio_only_mp4_is_audio_not_video():
    # voice notes are often labelled like videos ("isom"/"mp42") but have no video track
    assert sniff(_mp4(b"isom", [b"soun"])).format == "M4A"
    assert sniff(_mp4(b"mp42", [b"soun"])).kind == "audio"
    assert sniff(_mp4(b"isom", [b"vide", b"soun"])).kind == "video"
    assert sniff(_mp4(b"qt  ", [b"vide"])).format == "MOV"
