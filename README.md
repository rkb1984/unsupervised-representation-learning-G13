# Unsupervised Representation Learning

A comparative experimental study of Principal Component Analysis (PCA), single-layer autoencoders and deep convolutional autoencoders using MNIST and CIFAR-10.

## Project Overview

This project investigates the effectiveness of linear and nonlinear dimensionality reduction techniques in learning compact representations of high-dimensional image data.

Each representation learning technique compresses a 28 × 28 grayscale image containing 784 pixel values into a 28-dimensional latent representation.

The learned representations are evaluated using image reconstruction quality and downstream multiclass classification performance.

## Research Objectives

- Compare linear and nonlinear representation learning methods.
- Evaluate reconstruction quality using average per-image Peak Signal-to-Noise Ratio (PSNR).
- Evaluate latent representations using logistic regression classification.
- Investigate the effect of network depth and convolutional feature extraction.
- Establish a reproducible experimental methodology.

## Datasets

| Dataset | Training Images Used | Test Images | Image Dimensions | Classes |
|---|---:|---:|---|---:|
| MNIST | 50,000 | 10,000 | 28 × 28 × 1 | 10 |
| CIFAR-10 | 50,000 | 10,000 | 28 × 28 × 1 | 10 |

CIFAR-10 images are converted to grayscale and resized to 28 × 28. All pixel intensities are normalized to the interval [0, 1].

MNIST training images are reproducibly sampled to obtain 50,000 examples from the original 60,000-image training split.

## Experiments

### Task 1: Principal Component Analysis

Standard PCA using the 28 leading principal components as a linear dimensionality reduction baseline.

### Task 2: Single-Layer Autoencoder

An undercomplete nonlinear autoencoder with architecture 784–28–784.

### Task 3: Deep Convolutional Autoencoder

A convolutional encoder-decoder architecture with a strictly 28-dimensional latent representation.

### Task 4: Comparative Analysis

Quantitative and qualitative comparison of the three representation learning techniques.

## Evaluation Metrics

- Average per-image PSNR in decibels
- Five-fold stratified cross-validation accuracy on encoded test features
- Independent held-out test classification accuracy
- Training and validation reconstruction loss
- Computational complexity and training time

## Technology Stack

- Python
- Google Colab
- TensorFlow and Keras
- Scikit-Learn
- NumPy
- Pandas
- Matplotlib
- Git and GitHub

## Reproducibility

All experiments use consistent preprocessing, fixed random seeds, identical latent dimensionality and comparable classifier configurations.

Each notebook is designed to execute independently in Google Colab.

## Repository Layout

| Folder | Contents |
|---|---|
| `task_1/` | PCA notebook, metrics, per-image PSNR, eigenvalues, figures |
| `task_2/` | Single-layer autoencoder notebook, metrics, figures, activation check |
| `task_3/` | Deep convolutional autoencoder notebook, metrics, training history, figures |
| `task_4/` | Comparative report (Markdown source and PDF) |

Each task folder has `notebooks/`, `results/` and `figures/`. The submission is the three notebooks in `task_*/notebooks/` plus `task_4/Task_4_Comparative_Report.pdf`.

## Results

Latent dimension 28 for every method. PSNR is the mean of per-image PSNR over all 10,000 test images. Test CV is 5-fold stratified cross-validation of logistic regression on the encoded test set. Held-out accuracy trains the classifier on the 50,000 encoded training images.

| Dataset | Method | Mean PSNR (dB) | Test CV accuracy | Held-out accuracy |
|---|---|---:|---:|---:|
| MNIST | PCA | 18.07 | 89.38% | 89.42% |
| MNIST | Single-layer AE | 20.21 | 88.89% | 89.41% |
| MNIST | Deep conv AE | 25.95 | 90.99% | 90.88% |
| CIFAR-10 | PCA | 21.80 | 29.02% | 29.74% |
| CIFAR-10 | Single-layer AE | 21.55 | 28.90% | 29.77% |
| CIFAR-10 | Deep conv AE | 22.09 | 29.18% | 29.86% |

See `task_4/` for the full comparison.

## Contributions

Contributors should create a feature branch and submit a pull request containing a description of the proposed changes, experimental evidence and relevant evaluation metrics.

## Academic Context

This project is developed as part of the Unsupervised Deep Learning course (AIMLCZG533), BITS Pilani Work Integrated Learning Programmes.

## Project Status

Tasks 1-4 complete. All notebooks are executed with outputs.
