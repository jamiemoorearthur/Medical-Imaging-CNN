# Medical Imaging CNN Mini Project

## Overall aim

This mini project demonstrates how artificial intelligence can be used to classify medical images with a convolutional neural network (CNN). The workflow downloads the SIIM medical-imaging dataset, loads DICOM scans, prepares image arrays, trains several small CNN models, and selects the best hidden-layer configuration.

The project is educational and experimental. It is not a clinical diagnostic system and must not be used to make medical decisions.

## Project goal

The goal is to compare CNN models with different numbers of neurons in the final hidden dense layer:

```text
2, 4, 8, 16, 32, and 64 neurons
```

The model with the highest validation accuracy is reported as the best configuration, evaluated on the held-out test set, and saved as:

```text
medical_image_cnn_best.keras
```

## Important terminology

This notebook performs **image classification**, not image generation.

- Classification predicts a label for an existing image.
- Generation creates a new synthetic image, usually with a GAN, VAE, or diffusion model.

In this project, the example label is the `Contrast` field in `overview.csv`. This label is used to demonstrate the pipeline and should not be interpreted as a disease diagnosis.

## Dataset

The notebook downloads:

```python
kagglehub.dataset_download("kmader/siim-medical-images")
```

The dataset contains DICOM files and an `overview.csv` metadata file. The notebook searches recursively for both resources, so it does not depend on a fixed folder name.

## Notebook breakdown

### Step 1 — imports and dataset

The first step imports TensorFlow, pandas, NumPy, pydicom, Pillow, and scikit-learn. It then uses the existing KaggleHub cache when available and downloads the dataset only when necessary.

### Step 2 — discover files

The second step searches the dataset recursively for:

- `overview.csv`
- DICOM files ending in `.dcm`

It prints the discovered paths and number of files. A clear error is raised if the required files cannot be found.

### Step 3 — load images and labels

Each DICOM image is:

1. Read with `pydicom`.
2. Converted to floating-point pixel values.
3. Normalized to approximately 0–1.
4. Resized to `128 × 128` pixels.
5. Given a single grayscale channel.

The `Contrast` metadata field is converted into a binary label.

### Step 4 — split the data

The images are split into:

- 70% training data
- 20% validation data
- 10% test data

The training set updates model weights. The validation set compares configurations during development. The test set is reserved for the final evaluation.

### Step 5 — train and compare CNNs

Every candidate model uses:

- Two convolutional layers
- Max-pooling layers
- A flattening layer
- One dense hidden layer
- Dropout regularization
- A sigmoid output for binary classification

The dense layer is varied from 2 to 64 neurons. The notebook prints the best validation accuracy for each setting and then prints the overall best configuration.

## CNN structure

```text
128 × 128 grayscale image
        ↓
Conv2D: 16 filters
        ↓
Max pooling
        ↓
Conv2D: 32 filters
        ↓
Max pooling
        ↓
Flatten
        ↓
Dense: 2, 4, 8, 16, 32, or 64 neurons
        ↓
Dropout: 30%
        ↓
Sigmoid output
```

## Why compare neuron counts?

The number of dense-layer neurons controls part of the model's capacity. Very few neurons may underfit the data, while more neurons can learn richer patterns but may overfit, especially with a small dataset. Comparing several sizes provides a simple experiment for finding a suitable configuration.

## Running the project

Open:

```text
Building AI for medical Imaging Using CNN.ipynb
```

Run the cells from Step 1 through Step 5 in order. The model file is created after successful completion of Step 5.

## Limitations and next steps

The dataset is small, and the example target is metadata-based rather than a validated clinical diagnosis. A stronger project would use clinically reviewed labels, patient-level splitting to prevent data leakage, class-balance analysis, confusion matrices, sensitivity, specificity, and external validation.

If the future goal is truly **medical image generation**, this project would need a different architecture and objective, such as a conditional GAN, variational autoencoder, or diffusion model. Generated images would also require rigorous clinical and privacy validation.
