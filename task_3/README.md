# Task 3 - Deep Convolutional Autoencoder

Deep convolutional autoencoder with a strictly 28-dimensional latent space, trained on MNIST and grayscale CIFAR-10 and evaluated under the same protocol as Task 1 (PCA) and Task 2 (single-layer autoencoder).

## Contents

| Path | Description |
|---|---|
| `notebooks/Task_3_Conv_AE.ipynb` | The experiment, runnable top to bottom in Google Colab |
| `figures/deep_conv_ae/` | Loss curves, reconstructions and latent space figures |
| `results/` | Metrics, per-fold scores, per-image PSNR and the software versions |

## Experimental Configuration

- Datasets: MNIST and grayscale CIFAR-10, 28 x 28, intensities in [0, 1]
- Training samples: 50,000 per dataset (MNIST stratified down from 60,000, seed 42)
- Test samples: 10,000 per dataset, official splits
- Original dimensions: 784
- Latent dimensions: 28
- Random seed: 42
- Classifier: multiclass logistic regression, C = 1, LBFGS, 2,000 iterations
- Evaluation: average per-image PSNR and five-fold stratified cross-validation

## Architecture

Encoder, six convolutional stages with batch normalization and ReLU, halving resolution twice:

```
28 x 28 x 1
  -> Conv 3x3, 32          28 x 28 x 32
  -> Conv 3x3, 32          28 x 28 x 32
  -> Conv 3x3, 64, s2      14 x 14 x 64
  -> Conv 3x3, 64          14 x 14 x 64
  -> Conv 3x3, 128, s2       7 x 7 x 128
  -> Conv 3x3, 128           7 x 7 x 128
  -> Flatten                    6272
  -> Dense 28, linear             28
```

Decoder mirrors it: `Dense(7*7*128)`, one convolution per resolution, and two transposed convolutions taking 7 -> 14 -> 28, ending in a 3x3 convolution with a sigmoid so every output pixel lands in [0, 1].

Design notes:

- Resolutions 28, 14 and 7 divide evenly, so no stage needs cropping or asymmetric padding.
- Downsampling uses strided convolutions rather than max pooling, so the decoder can mirror it exactly.
- The `Dense(28)` layer is the only path from encoder to decoder. There is no skip connection around it, otherwise the reported PSNR would not be the PSNR of a 28-dimensional code.
- The latent activation is linear. A sigmoid saturates and discards magnitude in a layer only 28 units wide, and the nonlinearity already lives in the convolutional stages.

## Training

| Setting | Value |
|---|---|
| Loss | Mean squared error |
| Optimizer | Adam, learning rate 1e-3 |
| Batch size | 128 |
| Max epochs | 150 |
| Early stopping | patience 20, restore best weights |
| Reduce LR on plateau | factor 0.5, patience 8, floor 1e-5 |
| Validation split | 10% of the training images, seed 42 |

Model selection uses only the validation split. The official test split is touched once, for the final metrics.

## Results

Produced by running `notebooks/Task_3_Conv_AE.ipynb` top to bottom.

| Metric | MNIST | CIFAR-10 |
|---|---:|---:|
| Average per-image PSNR (dB) | 25.95 | 22.09 |
| Test CV accuracy (5-fold) | 90.99% | 29.18% |
| Test CV standard deviation | 0.73 pp | 0.86 pp |
| Held-out test accuracy | 90.88% | 29.86% |
| Training-feature CV accuracy | 90.48% | 29.75% |
| Best validation MSE | 0.00332 | 0.00741 |
| Epochs trained | 74 | 41 |
| Training time (s) | 686 | 356 |
| Total parameters | 951,389 | 951,389 |

### Comparison with Tasks 1 and 2

Same preprocessing, same 50,000 / 10,000 splits, same 28-dimensional code and the same logistic regression probe, so the differences come from the representation.

| Dataset | Model | PSNR (dB) | Test CV accuracy | Held-out accuracy |
|---|---|---:|---:|---:|
| MNIST | Task 1, PCA | 18.07 | 89.38% | 89.42% |
| MNIST | Task 2, single-layer AE | 20.21 | 88.89% | 89.41% |
| MNIST | **Task 3, deep conv AE** | **25.95** | **90.99%** | **90.88%** |
| CIFAR-10 | Task 1, PCA | 21.80 | 29.02% | 29.74% |
| CIFAR-10 | Task 2, single-layer AE | 21.55 | 28.90% | 29.77% |
| CIFAR-10 | **Task 3, deep conv AE** | **22.09** | **29.18%** | **29.86%** |

### Per-fold cross-validation accuracy on the encoded test data

| Dataset | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 92.05% | 91.05% | 89.90% | 90.55% | 91.40% | 90.99% |
| CIFAR-10 | 30.25% | 27.95% | 30.00% | 29.15% | 28.55% | 29.18% |
