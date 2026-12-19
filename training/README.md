# Training the AI image detector (Kaggle)

1. On kaggle.com, **Create → New Notebook → File → Import Notebook** and upload
   `ai_detector_kaggle.ipynb`.
2. In the notebook's sidebar settings: **Accelerator: GPU**, **Internet: On**.
3. **Add Input**: a dataset of real photos and AI-generated images. Varied is better: many
   generators and many kinds of real photos. Avoid tiny-image sets such as CIFAKE (32×32).
4. Edit the settings cell (`DATASET_NAME`, and the CSV settings if your dataset uses a CSV),
   then **Run All**. Check the printed class counts and the sample images first.
5. When it finishes, check the printed `accuracy` (aim for 0.85+) and `false_alarm_rate`
   (aim for under 0.10), then download `ai_detector.onnx` and `ai_detector.json` from the
   **Output** tab into [models/](../models/).

`build_notebook.py` regenerates the notebook from its source:
`python training/build_notebook.py training/ai_detector_kaggle.ipynb`.

The notebook's non-training steps (data loading, 5-crop evaluation, ONNX export and the
OpenCV check) were smoke-tested on a dummy dataset; training itself runs only on Kaggle.
