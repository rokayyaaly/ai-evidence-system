# Trained models

Each model is a pair of files produced by its Kaggle notebook in [training/](../training/):

| Files | Notebook | Used for |
|---|---|---|
| `ai_detector.onnx` + `.json` | `ai_detector_kaggle.ipynb` | AI-generated images (installed) |
| `splice_detector.onnx` + `.json` | `splice_detector_kaggle.ipynb` | pasted-in / painted-over regions, with a heatmap |
| `voice_detector.onnx` + `.json` | `voice_detector_kaggle.ipynb` | synthetic / AI-cloned speech |

Put both files of a model here, commit and push. Vercel redeploys and `/api/health` shows
`"<name>_model": {"installed": true, ...}`. A missing model is skipped; the rest of the analysis
runs as before.

**Size:** the models run on OpenCV's built-in `cv2.dnn`, which the project already uses, so they
add no Python packages, only the `.onnx` files (about 16–18 MB each). If the Vercel function
gets too big, don't commit a model: upload it somewhere public (e.g. a GitHub release or Hugging
Face) and set `AI_MODEL_URL`, `SPLICE_MODEL_URL` or `VOICE_MODEL_URL` to the `.onnx` link (the
`.json` must sit next to it with the same name). It is downloaded once per server instance into
`/tmp`.

**Safety:** a model's weight in the risk score follows the accuracy recorded in its `.json`
(the field-test accuracy on your own files when present): full weight at 85% or higher, reduced
at 75–85%, and below 75% the result is shown but not counted.
