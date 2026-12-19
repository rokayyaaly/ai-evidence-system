# AI Evidence Authentication System

Upload an image, audio recording or video and get a forensic screening report:
a risk score, the individual checks behind it, visual aids for a human
examiner, and chain-of-custody details (SHA-256 hash, case ID, timestamps).

> **Screening, not proof.** The checks are signal-processing heuristics. They
> point an examiner at things worth a closer look; they do not decide whether
> evidence is genuine. See [Accuracy](#accuracy) before relying on any score.

## What it checks

| Media | Checks | Visuals |
|---|---|---|
| Images (JPEG, PNG, WEBP, BMP, TIFF, GIF) | Cloned regions (copy-move, ORB keypoint matching with repeating-pattern rejection) · AI-generator metadata (C2PA, IPTC `trainedAlgorithmicMedia`, Stable Diffusion/ComfyUI parameters) · editing software · capture vs. modify date · noise consistency · error level analysis at the file's own JPEG quality | ELA heatmap, clone map |
| Video (MP4, MOV, AVI, WEBM/MKV) | Cuts in what should be one take · duplicated frames during motion · cloned regions in sampled frames · editor/re-encoder signatures | Frame strip, frame-change timeline with cuts marked |
| Audio (WAV, MP3, FLAC, OGG) | Background-noise jumps · inserted digital silence · splice clicks · bandwidth (upsampled from a phone-quality source) | Spectrogram |

The file type is read from the file's bytes, not its name. Each finding has a
suspicion (0–1) and a weight; they combine into a 0–100 score
([backend/detectors/scoring.py](backend/detectors/scoring.py)):
0–25 low, 25–55 inconclusive, 55+ likely manipulated.

## Project layout

```
api/index.py              Vercel entry point (imports the FastAPI app)
backend/
  app.py                  API: GET /api/health, POST /api/analyze
  analyzer.py             routes a file to the right detector
  filetype.py             identifies files by content (magic bytes)
  custody.py              hashes, case IDs, evidence copy, custody log
  config.py               settings from environment variables
  detectors/              image, video, audio detectors + scoring
frontend/                 React app (Create React App)
scripts/evaluate.py       measures accuracy on a labelled dataset
tests/                    pytest suite (synthetic evidence fixtures)
vercel.json               build + routing for Vercel
```

## Run locally

Needs Python 3.11+ and Node 18+.

```bash
# backend, from the repository root
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
uvicorn backend.app:app --reload  # http://127.0.0.1:8000/docs

# frontend, in a second terminal
cd frontend
npm install
npm start                         # http://localhost:3000, /api is proxied to :8000
```

Tests: `pytest` (backend) and `cd frontend && npm test` (frontend).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` | `4` | Largest accepted upload. Vercel caps request bodies at 4.5 MB. |
| `EVIDENCE_DIR` | `backend/uploads` locally, off on Vercel | Where an untouched copy of each file (named by its SHA-256) and `custody_log.jsonl` are kept. Empty disables storage. |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Origins allowed to call the API from a browser. Not needed when frontend and API share a domain. |
| `REACT_APP_API_URL` | empty (same origin) | Frontend: API location, if hosted separately. |

## Deploy to Vercel

The repository deploys as one Vercel project: the React build is served as
static files and `api/index.py` runs the API as a Python function.

```bash
npx vercel login
npx vercel --prod
```

Limits on Vercel: uploads up to 4 MB (short video clips only), 60 s per
analysis, and no evidence storage (the filesystem is temporary), so the
report's hash is the record; keep the original file yourself.

## Accuracy

Measured with `scripts/evaluate.py` on 17 genuine camera photos (including
re-saved copies) and 24 tampered versions of them:

* **No false alarms** on the genuine photos.
* **Cloned regions:** 7 of 8 detected.
* **Splices and partial recompression:** mostly **not** detected. ELA's
  global statistics overlap between genuine and tampered images, so ELA
  carries little weight in the score; its heatmap is for a human to read.

That set is small and partly synthetic. Before using the score for anything,
run the script on a real labelled dataset:

```bash
python scripts/evaluate.py path/to/dataset --details   # needs authentic/ and tampered/ subfolders
```

## Roadmap

1. **Trained models**: a splice/inpainting localisation model (e.g. TruFor,
   CAT-Net) and AI-generated-image, deepfake-video and synthetic-voice
   classifiers. These are too large for a Vercel function: host them on a
   GPU service (Modal, Replicate, Hugging Face Inference Endpoints) and have
   the API call it.
2. **Persistent cases**: database and object storage (e.g. Vercel Postgres +
   Blob, or S3) so evidence, reports and the custody log survive between
   requests; direct-to-storage uploads to lift the 4 MB limit.
3. **Accounts and audit**: sign-in, per-user case lists, and an
   append-only audit trail of who viewed or exported what.
4. **Signed reports**: PDF export with the report hash signed by the server,
   and C2PA manifest verification.
5. **Calibration**: tune thresholds on a real dataset and report accuracy
   per check.
