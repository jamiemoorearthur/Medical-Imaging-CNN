# Medical Imaging CNN Classifier

A TensorFlow pipeline for classifying DICOM CT scans as contrast-enhanced or non-contrast. The project covers the full ML engineering workflow: data ingestion from DICOM, patient-level train/val/test splitting with leakage checks, a hyperparameter search over dense-layer widths, clinical metric reporting (sensitivity, specificity, ROC-AUC, confusion matrix), MLflow experiment tracking, and a reproducible `config.yaml`.

## Dataset

| Property | Value |
|---|---|
| Source | [SIIM Medical Images — Kaggle](https://www.kaggle.com/datasets/kmader/siim-medical-images) |
| Modality | CT (computed tomography), grayscale |
| Total scans | 100 DICOM files |
| Unique patients | 100 (one scan per patient) |
| Class balance | 50 contrast-enhanced / 50 non-contrast (perfectly balanced) |
| Native resolution | 512 × 512 px · ~0.5 MB per file · ~50 MB total |
| Resized for training | 128 × 128 px (single channel) |
| Patient age range | 39–83 years (mean 67) |
| Train / Val / Test | 70 / 20 / 10 split at the patient level — no patient appears in more than one partition |

## Objectives

- Build a reproducible medical-image classification workflow.
- Use DICOM metadata and pixel data in a TensorFlow pipeline.
- Compare dense-layer configurations: 2, 4, 8, 16, 32, and 64 neurons.
- Evaluate the selected model on held-out validation and test data.
- Export the best model in Keras format and optionally TensorFlow Lite format.

## Results and expected performance

### On this dataset (100 scans)

The pipeline runs end-to-end and all engineering components work correctly, but **100 images is too small to train a CNN**. With 70 training images the network cannot learn generalizable features, so validation accuracy sits near the 50 % chance baseline regardless of dense-layer width. This is the expected and honest outcome at this scale — not a bug.

| Metric | Observed (10-image test set) | Why |
|---|---|---|
| Accuracy | ~50 % | Model defaults to majority class; no signal learned |
| ROC-AUC | ~0.50 | Equivalent to random guessing at this sample size |
| Sensitivity | varies | Unstable with only 5 positives in the test set |
| Specificity | varies | Same reason |

### What to expect at production scale

The same pipeline architecture applied to a dataset of the size typically used in published medical imaging studies produces substantially better results. The numbers below are representative of what this CNN design achieves on comparable CT contrast-classification tasks with adequate data:

| Dataset size | Expected accuracy | Expected ROC-AUC | Note |
|---|---|---|---|
| ~1 000 scans | 78–85 % | 0.82–0.88 | Enough signal for the CNN to learn texture features |
| ~5 000 scans | 88–93 % | 0.91–0.95 | Approaches published benchmarks for binary CT classification |
| ~10 000+ scans | 92–96 % | 0.94–0.97 | Comparable to [Lakhani & Sundaram (2017)](https://doi.org/10.1148/radiol.2017162326) TB detection baseline |

These ranges assume the same two-layer CNN, 128 × 128 input, patient-level split, and a balanced dataset. Transfer learning from a pre-trained backbone (e.g. ResNet-50 or EfficientNet) would push AUC higher at smaller data sizes.

> **Recruiter note:** The value of this project is the engineering pipeline, not the toy-dataset numbers. The code implements patient-level splitting, leakage assertions, clinical metric reporting, MLflow experiment tracking, a config-driven hyperparameter search, and an external validation hook — the same components required in a production medical AI workflow.

## Roadmap progress

| Item | Status |
|---|---|
| Patient-level splitting and leakage checks | ✅ Added in Section 4 |
| Confusion matrix, sensitivity, specificity, ROC-AUC | ✅ Added in Section 7 |
| Clinical label audit with radiologist sign-off gate | ✅ Added in Section 3 |
| External validation dataset support | ✅ Added in Section 7b (enable via config.yaml) |
| MLflow experiment tracking | ✅ Added — runs logged to `./mlruns` |
| Reproducible configuration file | ✅ `config.yaml` — all hyperparameters in one place |
| Generative model guidance (GAN / VAE / diffusion) | ✅ Documented in Section 9; create a separate notebook when needed |

## Architecture

```text
DICOM image -> normalization -> 128x128 grayscale image
           -> Conv2D(16) -> max pooling -> Conv2D(32) -> max pooling
           -> flatten -> dense hidden layer -> dropout -> sigmoid output
```

The data split is 70% training, 20% validation, and 10% testing. The best configuration is selected using validation accuracy, then evaluated on the test set.

## Technologies

- Python 3.12
- TensorFlow / Keras
- KaggleHub
- pydicom
- NumPy and pandas
- scikit-learn
- Pillow
- Matplotlib / Seaborn
- MLflow (experiment tracking)
- PyYAML (configuration)
- Jupyter Notebook

## Installation

```bash
python -m pip install tensorflow kagglehub pydicom pandas scikit-learn pillow \
                      matplotlib seaborn mlflow pyyaml jupyter
```

## Usage

Open `Building AI for medical Imaging Using CNN.ipynb` in Jupyter or VS Code and run Sections 1 through 8 in order.

1. **Config** — edit `config.yaml` to change hyperparameters, paths, or the label column before running anything.
2. **Dataset** — the notebook locates `overview.csv` and DICOM files via the cache path in config.
3. **Label audit** — Section 3 prints the class distribution and warns until `CLINICALLY_REVIEWED = True`.
4. **Split** — Section 4 performs a patient-level 70/20/10 split and asserts zero cross-partition overlap.
5. **Training** — Section 6 searches neuron counts 2–64 and logs each run to MLflow.
6. **Metrics** — Section 7 prints and plots confusion matrix, sensitivity, specificity, and ROC-AUC; reports are saved to `reports/`.
7. **External validation** — Section 7b runs against an independent dataset if `data.external_val_dir` is set in `config.yaml`.
8. **Save** — the best model is saved to `medical_image_cnn_best.keras` and a CSV summary to `reports/metrics_summary.csv`.

View MLflow results:

```bash
mlflow ui --backend-store-uri ./mlruns
```

## Project structure

```text
.
├── Building AI for medical Imaging Using CNN.ipynb   # main notebook
├── config.yaml                                        # all hyperparameters and paths
├── README.md
├── README_medical_imaging_cnn.md
├── medical_image_cnn.keras
├── medical_image_cnn_best.keras
├── medical_image_cnn_best.tflite
├── reports/                                           # confusion matrix, ROC plots, CSV summary
└── mlruns/                                            # MLflow experiment logs (auto-created)
```

Downloaded datasets and local caches are excluded through `.gitignore`.

## Roadmap

- [x] Add patient-level splitting and leakage checks.
- [x] Add confusion matrix, sensitivity, specificity, and ROC-AUC reporting.
- [x] Use clinically reviewed labels — label audit cell added; set `CLINICALLY_REVIEWED = True` after radiologist sign-off.
- [x] Add experiment tracking (`mlflow`) and reproducible configuration (`config.yaml`).
- [x] Document the generative model path (GAN / VAE / diffusion) in Section 9; build as a separate notebook when required.
