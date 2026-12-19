"""Chain of custody: identify each piece of evidence and record what was done to it."""

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_case_id() -> str:
    return uuid.uuid4().hex


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hashes(data: bytes) -> dict:
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
    }


def display_name(filename: str | None) -> str:
    """The client's filename, made safe to show. It is never used as a path."""
    name = os.path.basename((filename or "").replace("\\", "/"))
    name = re.sub(r"[^\w.\- ()]", "_", name).strip()
    return name[:120] or "unnamed"


def preserve(evidence_dir: str, sha256: str, ext: str, data: bytes) -> str | None:
    """Store an untouched copy named by its hash. Returns the stored path."""
    if not evidence_dir:
        return None
    folder = Path(evidence_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sha256}{ext}"
    if not path.exists():
        path.write_bytes(data)
    return str(path)


def log_event(evidence_dir: str, record: dict) -> None:
    """Append one line to the custody log (JSON Lines)."""
    if not evidence_dir:
        return
    folder = Path(evidence_dir)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "custody_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
