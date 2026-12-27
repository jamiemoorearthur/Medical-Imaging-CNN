# Medical Imaging CNN Classifier

An educational TensorFlow project for classifying DICOM medical images with a small convolutional neural network (CNN). The notebook downloads or reuses the SIIM medical-images dataset, discovers DICOM files and metadata, preprocesses grayscale images, compares hidden-layer sizes from 2 through 64 neurons, and exports the best model.

## Objectives

- Build a reproducible medical-image classification workflow.
- Use DICOM metadata and pixel data in a TensorFlow pipeline.
- Compare dense-layer configurations: 2, 4, 8, 16, 32, and 64 neurons.
- Evaluate the selected model on held-out validation and test data.
- Export the best model in Keras format and optionally TensorFlow Lite format.

This is a research/learning prototype, not a clinical diagnostic tool. The example `Contrast` label is a metadata demonstration and must not be interpreted as a disease diagnosis.

## Architecture

```text
DICOM image -> normalization -> 128x128 grayscale image
           -> Conv2D(16) -> max pooling -> Conv2D(32) -> max pooling
           -> flatten -> dense hidden layer -> dropout -> sigmoid output
```

flowchart TD
    A["1. Data Acquisition<br/>SIIM Dataset via KaggleHub"] --> B["2. DICOM Ingestion<br/>Image Files + Metadata"]
    B --> C["3. Data Preprocessing<br/>Grayscale + 128×128 Normalisation"]
    C --> D["4. Dataset Partitioning<br/>70% Training / 20% Validation / 10% Testing"]
    D --> E["5. CNN Model Construction<br/>Convolution + Pooling + Dense Layers"]
    E --> F["6. Hyperparameter Evaluation<br/>Dense Layer Sizes: 2–64"]
    F --> G["7. Model Validation<br/>Validation Accuracy"]
    G --> H["8. Final Model Testing<br/>Held-Out Test Dataset"]
    H --> I["9. Model Export<br/>Keras / TensorFlow Lite"]
    I --> J["10. Inference-Ready AI Component"]

The data split is 70% training, 20% validation, and 10% testing. The best configuration is selected using validation accuracy, then evaluated on the test set.

## Technologies

- Python 3.12
- TensorFlow / Keras
- KaggleHub
- pydicom
- NumPy and pandas
- scikit-learn
- Pillow
- Jupyter Notebook

## Installation

```bash
python -m pip install tensorflow kagglehub pydicom pandas scikit-learn pillow jupyter
```

## Usage

Open `Building AI for medical Imaging Using CNN.ipynb` in Jupyter or VS Code and run Steps 1 through 5 in order. The notebook locates `overview.csv` and DICOM files, normalizes and resizes images, creates the 70/20/10 split, tests each neuron configuration, prints the best setting, evaluates it, and saves `medical_image_cnn_best.keras`.

## Project structure

```text
.
├── Building AI for medical Imaging Using CNN.ipynb
├── README.md
├── README_medical_imaging_cnn.md
├── medical_image_cnn.keras
├── medical_image_cnn_best.keras
└── medical_image_cnn_best.tflite
```

Downloaded datasets and local caches are excluded through `.gitignore`.

## Roadmap

- Add patient-level splitting and leakage checks.
- Add confusion matrix, sensitivity, specificity, and ROC-AUC reporting.
- Use clinically reviewed labels and external validation data.
- Add experiment tracking and reproducible configuration files.
- Develop a separate GAN, VAE, or diffusion pipeline if image generation is required; this repository currently performs classification.
