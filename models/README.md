# AI image detector model

Put the two files produced by the Kaggle notebook
([training/ai_detector_kaggle.ipynb](../training/ai_detector_kaggle.ipynb)) here:

```
models/ai_detector.onnx   the network (~16 MB for EfficientNet-B0)
models/ai_detector.json   its settings: input size, normalisation, threshold, test accuracy
```

Then commit and push. Vercel redeploys and `/api/health` shows
`"ai_model": {"installed": true, ...}`. Without these files the site works as before,
just without the model's opinion.

**Size budget (Vercel, 250 MB):** the model runs on OpenCV's built-in `cv2.dnn`, which the
project already uses, so it adds no Python packages, only the `.onnx` file. Keep the model
under ~50 MB. For a bigger model, don't commit it: upload it somewhere public (e.g. a GitHub
release or Hugging Face) and set the Vercel environment variable `AI_MODEL_URL` to the `.onnx`
link (the `.json` must sit next to it with the same name). It is downloaded once per server
instance into `/tmp`.

**Safety:** the model's weight in the risk score follows the accuracy recorded in the `.json`:
full weight at 85% or higher, half at 75–85%, and below 75% it is shown but not counted.
