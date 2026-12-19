# Veritrace: AI evidence authentication

Upload an image, audio recording or video and get a forensic screening report:
a risk score, the individual checks behind it, visual aids for a human
examiner, and chain-of-custody details (SHA-256 hash, case ID, timestamps).

> **Screening, not proof.** The checks are signal-processing heuristics. They
> point an examiner at things worth a closer look; they do not decide whether
> evidence is genuine. See [Accuracy](#accuracy) before relying on any score.

## What it checks

| Media | Checks | Visuals |
|---|---|---|
| Images (JPEG, PNG, WEBP, BMP, TIFF, GIF) | Trained AI-image detector · trained splice/inpainting detector (when installed, see below) · cloned regions (copy-move, ORB keypoint matching with repeating-pattern rejection) · Content Credentials (C2PA manifest decoded: generator, recorded edits, AI source type) · AI-generator metadata (IPTC `trainedAlgorithmicMedia`, Stable Diffusion/ComfyUI parameters) · editing software · capture vs. modify date · noise consistency · error level analysis at the file's own JPEG quality | ELA heatmap, clone map, splice heatmap |
| Video (MP4, MOV, AVI, WEBM/MKV) | Cuts in what should be one take · duplicated frames during motion · cloned regions in sampled frames · editor/re-encoder signatures | Frame strip, frame-change timeline with cuts marked |
| Audio (WAV, MP3, FLAC, OGG; M4A/AAC converted to WAV in the browser) | Trained synthetic-voice detector (when installed) · background-noise jumps · inserted digital silence · splice clicks · bandwidth (upsampled from a phone-quality source) | Spectrogram |

Photos over the upload limit are resized in the browser first (the original's SHA-256 is
recorded and its EXIF/XMP metadata copied). Reports can be downloaded as PDF or JSON.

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
  ratelimit.py            per-IP fair-use limit
  detectors/              image, video, audio detectors, C2PA reader, trained models, scoring
frontend/                 React app (Create React App)
models/                   trained ONNX models (see models/README.md)
training/                 Kaggle notebooks that train the models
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

## Trained models

Three optional models, each trained on Kaggle (see [training/README.md](training/README.md)) and
run with OpenCV's `cv2.dnn`, so they add no Python packages to the deployment:

| Model | Notebook | Files in `models/` | Status |
|---|---|---|---|
| AI-generated images | [ai_detector_kaggle.ipynb](training/ai_detector_kaggle.ipynb) | `ai_detector.onnx/.json` (16 MB) | installed |
| Splicing / inpainting (heatmap) | [splice_detector_kaggle.ipynb](training/splice_detector_kaggle.ipynb) | `splice_detector.onnx/.json` (18 MB) | train on Kaggle |
| Synthetic / cloned voice | [voice_detector_kaggle.ipynb](training/voice_detector_kaggle.ipynb) | `voice_detector.onnx/.json` (16 MB) | train on Kaggle |

A missing model is skipped. Each model's weight in the score follows the accuracy recorded in
its `.json` (preferring the field test on your own files), so a weak model can't drive verdicts.

**Deployment size:** the Python packages unpack to about 263 MB on Linux (OpenCV alone is
173 MB) and the deployment with the AI model works. If Vercel reports the function is too big
after adding models, host them via the `*_MODEL_URL` variables instead
([models/README.md](models/README.md)).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` | `4` | Largest accepted upload. Vercel caps request bodies at 4.5 MB. |
| `EVIDENCE_DIR` | `backend/uploads` locally, off on Vercel | Where an untouched copy of each file (named by its SHA-256) and `custody_log.jsonl` are kept. Empty disables storage. |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Origins allowed to call the API from a browser. Not needed when frontend and API share a domain. |
| `AI_MODEL_PATH` / `AI_MODEL_URL` | `models/ai_detector.onnx` / none | Where the AI model is, or a link to download it from on first use. |
| `SPLICE_MODEL_PATH` / `SPLICE_MODEL_URL` | `models/splice_detector.onnx` / none | Same for the splice model. |
| `VOICE_MODEL_PATH` / `VOICE_MODEL_URL` | `models/voice_detector.onnx` / none | Same for the voice model. |
| `RATE_LIMIT` | `30/600` | Analyses allowed per client IP per window (`requests/seconds`); `0` turns it off. |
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

1. **Train the splice and voice models** on Kaggle and install them; retrain the AI detector
   with everyday photos and a field test (see [training/README.md](training/README.md)).
2. **Deepfake video**: a face-manipulation classifier for video frames.
3. **Persistent cases**: database and object storage (e.g. Vercel Postgres +
   Blob, or S3) so evidence, reports and the custody log survive between
   requests; direct-to-storage uploads to lift the 4 MB limit for video.
4. **Accounts and audit**: sign-in, per-user case lists, and an
   append-only audit trail of who viewed or exported what.
5. **Signed reports and verified credentials**: sign the PDF report's hash on the server;
   verify C2PA signatures against the trust list (install the `c2pa-python` package on a
   self-hosted server, about 40 MB, and the reader uses it automatically).
6. **Calibration**: tune thresholds on a real dataset and report accuracy per check.
