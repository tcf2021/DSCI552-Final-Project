# DSCI 552 Final Project: Transfer Learning for Scene Classification

Chengfeng Tang · GitHub: `tcf2021`

[Executed notebook](notebook/Tang_Chengfeng_FinalProject.ipynb) · [Three-page report](report/Tang_Chengfeng_FinalProject.pdf) · [All split-level metrics](results/metrics.csv)

I compared frozen ImageNet feature extractors on seven scenes: buildings, desert, forest, glacier, mountain, sea and street. The classifiers use the original course images. ResNet101 replaces the ResNet100 named in the assignment, as approved by Professor Rajati on Piazza.

## Official test set

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 0.9309 | 0.9323 | 0.9339 | 0.9330 | 0.9950 |
| ResNet101 | 0.9315 | 0.9338 | 0.9343 | 0.9340 | 0.9948 |
| EfficientNetB0 | 0.9268 | 0.9292 | 0.9293 | 0.9292 | 0.9946 |
| VGG16 | 0.9147 | 0.9158 | 0.9169 | 0.9162 | 0.9931 |

The validation-selected model was ResNet101. The highest observed test macro F1 was 0.9340 (ResNet101). The notebook compares the four models on the same 3,400 test images.

## Data and evaluation

The course folders contain 16,034 training and 3,400 test files. Exact file matching identified 32 training files with duplicates in the official test set, 20 training files with conflicting labels, and 62 redundant training copies. I left the official test set intact. The remaining 15,920 distinct eligible training files were split within class into 12,736 training and 3,184 validation images (seed 552). Every original filename, SHA-256 hash, split and exclusion is in [the manifest](results/manifest.csv).

All images are RGB and resized to 224 × 224. The four models share the same training and validation splits, the same augmented training views, and the same head and optimization settings. The single learned dense layer has seven ReLU scores followed by softmax. The batch normalization layer has no learned scale or offset. I chose the earliest epoch with minimum validation classification error and evaluated that restored checkpoint on all three splits. Precision, recall and F1 are macro-averaged; ROC AUC is macro one-vs-rest from softmax probabilities.

## Reproduction

Tested with Python 3.12, TensorFlow 2.20 and Keras 3.16. Run the following commands from the repository root:

```sh
python -m pip install -r requirements.txt
python -m jupyterlab notebook/Tang_Chengfeng_FinalProject.ipynb
```

For a new photograph, `python -m src.predict photo.jpg` loads the validation-selected model and prints all seven probabilities (`--model VGG16` selects a specific backbone). This single-image command uses float32 Keras inference.

The notebook runs from top to bottom and initially displays the saved full experiment. The 22 ZIP files under `data/shards/` contain all original images and extract automatically, without a Dropbox account. To repeat the four fits and rebuild the tables and plots:

```sh
python -m src.run --retrain
python -m src.verify
python -m src.pdf_report
```

The first full run downloads the four ImageNet weight files through Keras. It stores clean and augmented inputs and frozen features under `.cache/`; allow about 9 GB of free space. Subsequent fits reuse matching features. The submitted CPU run used bfloat16 for feature extraction, float32 for the heads, and OpenVINO compilation of the larger ResNet101 and VGG16 Keras graphs. The compiled feature vectors were checked against full-precision Keras inference. On another machine the script selects a supported path; `python -m src.run --retrain --engine tensorflow --policy float32` uses standard TensorFlow throughout. Hardware and precision can cause small differences. Test predictions never enter training or checkpoint selection.

| Path | Contents |
|---|---|
| `data/shards/`, `data/shards.csv` | Original course pixels, grouped by split and class; archive checksums |
| `src/data.py`, `src/features.py`, `src/compiled.py` | File audit, stratified split, training augmentation and frozen feature extraction |
| `src/train.py` | Keras classifier, optimizer, checkpoint selection and evaluation |
| `src/report.py` | Error curves, class confusion and paired test comparisons |
| `results/<model>/` | Restored `.keras` head, epoch history, per-image probabilities, per-class and per-split metrics, confusion matrices |
| `results/paired_f1_intervals.csv` | All six paired differences, from 5,000 stratified bootstrap resamples |

Sources: [Keras transfer learning](https://keras.io/guides/transfer_learning/), [Keras Applications](https://keras.io/api/applications/), [scikit-learn ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), and the [course announcement](https://piazza.com/class/mt7h6ldc1j86hm/post/205).
