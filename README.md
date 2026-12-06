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

## Results

Experimental results will be updated after completing model training and evaluation.

## Contributions

Contributors should create a feature branch and submit a pull request containing a description of the proposed changes, experimental evidence and relevant evaluation metrics.

## Academic Context

This project is developed as part of the Unsupervised Deep Learning course (AIMLCZG533), BITS Pilani Work Integrated Learning Programmes.

## Project Status

Under development. Experimental results are not yet available.
