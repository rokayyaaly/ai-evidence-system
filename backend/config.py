"""Runtime settings, read from environment variables."""

import os
from pathlib import Path

ON_VERCEL = bool(os.getenv("VERCEL"))

# Vercel rejects request bodies over 4.5 MB, so the default stays below that.
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "4"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)

# Where to keep a copy of each piece of evidence and the custody log.
# Off on Vercel (its filesystem is temporary); on by default locally.
_default_store = "" if ON_VERCEL else str(Path(__file__).parent / "uploads")
EVIDENCE_DIR = os.getenv("EVIDENCE_DIR", _default_store)

# Comma-separated list of origins allowed to call the API from a browser.
# Not needed on Vercel, where the frontend and API share one origin.
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if o.strip()
]

# Fair-use limit on analyses per client IP: "<requests>/<seconds>", or "0" to turn it off.
# Counted in memory per server instance (best effort on serverless hosting).
RATE_LIMIT = os.getenv("RATE_LIMIT", "30/600")
