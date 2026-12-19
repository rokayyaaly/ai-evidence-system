import hashlib
import json
from pathlib import Path

from backend import config


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_image_report_and_custody(client, photo_jpeg, tmp_path):
    r = client.post("/api/analyze", files={"file": ("../../etc/evil name?.jpg", photo_jpeg)})
    assert r.status_code == 200, r.text
    body = r.json()

    sha = hashlib.sha256(photo_jpeg).hexdigest()
    assert body["file"]["sha256"] == sha
    assert body["file"]["media_type"] == "image"
    assert body["file"]["name"] == "evil name_.jpg"
    assert body["analysis"]["kind"] == "image"
    assert 0 <= body["analysis"]["score"] <= 100
    assert body["analysis"]["visuals"]["ela_heatmap"].startswith("data:image/jpeg;base64,")

    evidence = tmp_path / "evidence"
    assert (evidence / f"{sha}.jpg").read_bytes() == photo_jpeg  # stored by hash, untouched
    log = [json.loads(line) for line in (evidence / "custody_log.jsonl").read_text().splitlines()]
    assert log[-1]["case_id"] == body["case_id"] and log[-1]["sha256"] == sha
    assert not any(Path(p).name.startswith("evil") for p in map(str, evidence.iterdir()))


def test_rejects_empty(client):
    r = client.post("/api/analyze", files={"file": ("x.jpg", b"")})
    assert r.status_code == 400


def test_rejects_unsupported(client):
    r = client.post("/api/analyze", files={"file": ("notes.txt", b"just some text, not evidence")})
    assert r.status_code == 415


def test_rejects_disguised_file(client):
    # A text file renamed to .jpg is identified by content, not name.
    r = client.post("/api/analyze", files={"file": ("photo.jpg", b"MZ\x90\x00 not an image")})
    assert r.status_code == 415


def test_rejects_corrupt_image(client, photo_jpeg):
    r = client.post("/api/analyze", files={"file": ("broken.jpg", photo_jpeg[:200])})
    assert r.status_code == 422


def test_rejects_oversize(client, monkeypatch, photo_jpeg):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/api/analyze", files={"file": ("big.jpg", photo_jpeg)})
    assert r.status_code == 413


def test_audio_and_video_route(client, clean_wav, continuous_video):
    a = client.post("/api/analyze", files={"file": ("a.wav", clean_wav)}).json()
    assert a["analysis"]["kind"] == "audio"
    v = client.post("/api/analyze", files={"file": ("v.avi", continuous_video)}).json()
    assert v["analysis"]["kind"] == "video"


def test_m4a_gets_a_clear_message(client):
    m4a = b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 64
    r = client.post("/api/analyze", files={"file": ("voice.m4a", m4a)})
    assert r.status_code == 415
    assert "M4A" in r.json()["detail"] and "browser" in r.json()["detail"]


def test_browser_converted_file_keeps_original_hash(client, clean_wav):
    original = "ab" * 32
    r = client.post(
        "/api/analyze",
        files={"file": ("voice.wav", clean_wav)},
        data={"original_name": "voice.m4a", "original_sha256": original.upper(),
              "original_size": "41000", "conversion": "M4A converted to WAV in the browser"},
    )
    assert r.status_code == 200, r.text
    f = r.json()["file"]
    assert f["original"]["sha256"] == original
    assert f["original"]["name"] == "voice.m4a" and f["original"]["hashed_by"] == "browser"
    assert f["sha256"] != original  # the analysed WAV has its own hash


def test_rejects_bad_original_hash(client, clean_wav):
    r = client.post("/api/analyze", files={"file": ("a.wav", clean_wav)},
                    data={"original_sha256": "not-a-hash"})
    assert r.status_code == 400
