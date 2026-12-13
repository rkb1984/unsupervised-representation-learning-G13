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

To be added after the notebook is executed in Colab.
