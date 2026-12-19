# Training the AI image detector (Kaggle)

1. On kaggle.com, **Create → New Notebook → File → Import Notebook** and upload
   `ai_detector_kaggle.ipynb`.
2. In the notebook's sidebar settings: **Accelerator: GPU** (P100 usually queues less than
   T4 x2; the notebook uses one GPU), **Internet: On**.
3. **Add Input**: datasets of real photos and AI-generated images. Varied is better: many
   generators and many kinds of real photos. Avoid tiny-image sets such as CIFAKE (32×32).
   The current model used *DeepDetect-2025* and *AI Detection Dataset*.
4. **Add everyday real photos** (the biggest improvement): add a dataset such as COCO 2017 or
   Flickr30k and put its folder in `EXTRA_REAL_DIRS`, for example
   `EXTRA_REAL_DIRS = ["/kaggle/input/coco-2017-dataset"]`. Each dataset gets a fair share of
   the per-class quota, so a big one can't drown out the others.
5. **Field test (recommended)**: create a small private Kaggle dataset with two folders,
   `real/` (20+ of your own phone photos, some sent through WhatsApp) and `ai/` (20+ images
   from current generators). Add it as input and set `FIELD_TEST_DIR`. These images are never
   trained on.
6. Set `DATASET_NAME`, then **Save Version → Save & Run All**. Check the printed counts per
   dataset and the sample images.
7. When it finishes, check:
   - `accuracy` (aim for 0.85+) and `false_alarm_rate` (aim for under 0.10)
   - `accuracy_after_social` (photos resized to 1600 px and saved as JPEG 70, like WhatsApp)
   - `field_accuracy` and the list of mistakes on your own images. The website uses
     `field_accuracy`, when present, to decide how much weight the model gets.
8. Download `ai_detector.onnx` and `ai_detector.json` from the **Output** tab into
   [models/](../models/), replacing the old files.

Half of the training images go through a WhatsApp-like resize and JPEG pass
(`SOCIAL_AUG_PROB`), so the model learns to ignore compression rather than use it as a shortcut.

`build_notebook.py` regenerates the notebook from its source:
`python training/build_notebook.py training/ai_detector_kaggle.ipynb`.

The notebook's non-training steps (data loading, per-dataset balancing, field test, 5-crop
evaluation, ONNX export and the OpenCV check) were smoke-tested on a dummy dataset; training
itself runs only on Kaggle.

## Other models

- `splice_detector_kaggle.ipynb`: finds pasted-in regions (splicing) and outputs a heatmap.
- `voice_detector_kaggle.ipynb`: AI-cloned / synthetic speech detector for audio.

Both follow the same steps and write their files for [models/](../models/); see the first cell
of each notebook.
