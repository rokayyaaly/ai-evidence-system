"""HTTP API for Veritrace, the evidence analysis system.

Run locally from the repository root:
    uvicorn backend.app:app --reload
"""

import logging
import math
import re

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from . import config, custody
from .analyzer import UnsupportedFile, analyze_bytes
from .detectors import splice_model, voice_model
from .detectors.ai_model import model_status
from .filetype import sniff
from .ratelimit import RateLimiter, client_ip

log = logging.getLogger("evidence")

DISCLAIMER = (
    "Automated screening only. These checks are heuristics that point to areas "
    "worth examining; they are not proof of authenticity or manipulation and "
    "must be confirmed by a qualified examiner before any decision is made."
)

app = FastAPI(title="Veritrace evidence analysis API", version="2.1.0")
limiter = RateLimiter(config.RATE_LIMIT)

if config.ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "stores_evidence": bool(config.EVIDENCE_DIR),
        "ai_model": model_status(),
        "splice_model": splice_model.MODEL.status(),
        "voice_model": voice_model.MODEL.status(),
    }


async def _read_limited(file: UploadFile) -> bytes:
    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File is larger than the {config.MAX_UPLOAD_MB:g} MB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    original_name: str | None = Form(None),
    original_sha256: str | None = Form(None),
    original_size: int | None = Form(None),
    conversion: str | None = Form(None),
) -> dict:
    """Analyse one file.

    When the browser had to convert the file first (M4A audio), it sends the
    original's name, size and SHA-256 so the report still identifies the exact
    file the user chose. Those values are reported as "computed by the browser".
    """
    wait = limiter.check(client_ip(request))
    if wait is not None:
        raise HTTPException(
            429,
            f"Too many analyses from your connection. Please try again in {math.ceil(wait / 60)} minute(s).",
            headers={"Retry-After": str(math.ceil(wait))},
        )

    data = await _read_limited(file)
    if not data:
        raise HTTPException(400, "The file is empty.")

    received_at = custody.utc_now()
    case_id = custody.new_case_id()
    name = custody.display_name(file.filename)
    kind = sniff(data)
    digests = custody.hashes(data)

    try:
        analysis = await run_in_threadpool(analyze_bytes, data, kind)
    except UnsupportedFile as e:
        raise HTTPException(415, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:  # keep the server up whatever the file contains
        log.exception("analysis failed for case %s", case_id)
        raise HTTPException(422, "The file could not be analysed. It may be corrupt.") from e

    original = None
    if original_sha256:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", original_sha256):
            raise HTTPException(400, "original_sha256 must be a 64-character hex SHA-256.")
        original = {
            "name": custody.display_name(original_name),
            "size": original_size,
            "sha256": original_sha256.lower(),
            "hashed_by": "browser",
            "conversion": (conversion or "converted in the browser")[:400],
        }

    stored = custody.preserve(config.EVIDENCE_DIR, digests["sha256"], kind.ext, data)
    custody.log_event(config.EVIDENCE_DIR, {
        "case_id": case_id,
        "event": "analyzed",
        "received_at": received_at,
        "completed_at": custody.utc_now(),
        "original_name": name,
        "size": len(data),
        **digests,
        "media_type": kind.kind,
        "score": analysis["score"],
        "verdict": analysis["verdict"],
        "stored_as": stored,
        "original": original,
    })

    return {
        "case_id": case_id,
        "received_at": received_at,
        "file": {
            "name": name,
            "size": len(data),
            "media_type": kind.kind,
            "format": kind.format,
            **digests,
            **({"original": original} if original else {}),
        },
        "analysis": analysis,
        "preserved": stored is not None,
        "disclaimer": DISCLAIMER,
    }
