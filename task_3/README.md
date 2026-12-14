# Task 3 - Deep Convolutional Autoencoder

Gollakota V S Raviteja, 2025AA05674
AIMLCZG533 Unsupervised Deep Learning, Group 13

A convolutional encoder-decoder that squeezes a 28x28 grayscale image down to 28 numbers and back. Run on MNIST and on CIFAR-10 converted to grayscale, and scored the same way as Task 1 (PCA) and Task 2 (the 784-28-784 autoencoder) so the three can be put side by side in Task 4.

The notebook is in `notebooks/`, the figures in `figures/deep_conv_ae/`, and the CSVs behind every number below in `results/`.

## Setup

Both datasets end up as 28x28 grayscale with intensities in [0, 1], 50,000 training images and 10,000 test images each. CIFAR-10 already has that split; MNIST has 60,000 training images, so 50,000 are drawn by stratified sampling with seed 42. Latent size is 28 and the seed is 42 everywhere.

The classifier is multiclass logistic regression, C = 1, LBFGS, 2,000 iterations, with the scaler inside the pipeline so it refits on each fold. All of this is copied from Tasks 1 and 2 rather than rewritten, because any difference in preprocessing or scoring would make the comparison meaningless.

## Architecture

Six convolutional stages, each followed by batch normalization and ReLU, halving the resolution twice on the way down:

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

The decoder is the same thing backwards: `Dense(7*7*128)`, a convolution at each resolution, two transposed convolutions taking 7 to 14 to 28, and a final 3x3 convolution with a sigmoid so the output pixels land in [0, 1] like the inputs. 951,389 parameters in total, 463,420 of them in the encoder.

A few things about why it is built this way. 28, 14 and 7 divide evenly, so nothing anywhere needs cropping or lopsided padding; going down one more stride-2 stage would give 4x4 and then the decoder has to crop 8x8 back to 7x7, which is a silly place to lose an afternoon. Downsampling is done with strided convolutions instead of max pooling so the decoder mirrors it exactly.

The `Dense(28)` is the only route from encoder to decoder, with nothing routed around it. If there were a skip connection the PSNR below would not be the PSNR of a 28-dimensional code, so the notebook asserts the shape rather than trusting it.

Unlike Task 2 the bottleneck activation is linear, not sigmoid. A sigmoid saturates and throws away magnitude in a layer that is only 28 units wide, and there is plenty of nonlinearity already in the six conv stages.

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
| Training augmentation | random horizontal flip, CIFAR-10 only |

MSE rather than binary cross-entropy because PSNR is computed from MSE, so the thing being optimised and the thing being reported agree.

Early stopping and the learning rate schedule both watch the validation split, which is carved out of the training images. The test set is used once, at the end, for the final numbers.

**Why flips on CIFAR-10.** The first run without augmentation overfitted on CIFAR-10. Validation MSE bottomed out at epoch 21 (0.00741) and then climbed, while training MSE kept falling to 0.0060. Mirroring training images left-to-right at random gives the network more varied natural images. With flips, validation MSE settles at 0.00685 and stays there, close to training MSE. MNIST gets no flips (a mirrored digit is not a digit) and did not overfit. The decision was made on validation loss only.

## Results

The committed outputs are from a CPU re-run of the notebook (TensorFlow 2.21, about 4.5 hours). The first version was run on a Colab T4.

| | MNIST | CIFAR-10 |
|---|---:|---:|
| Average per-image PSNR (dB) | 26.57 | 22.47 |
| Test CV accuracy (5-fold) | 90.85% | 29.89% |
| Test CV standard deviation | 0.43 pp | 0.80 pp |
| Held-out test accuracy | 91.13% | 30.36% |
| Best validation MSE | 0.00289 | 0.00685 |
| Epochs trained (best epoch) | 96 (76) | 67 (47) |

Early stopping ended both runs well before the 150-epoch cap.

The first version (no flips, Colab GPU) gave 25.95 dB / 90.99% on MNIST and 22.09 dB / 29.18% on CIFAR-10. On CIFAR-10 the gain comes from fixing the overfitting. On MNIST the setup is unchanged, so the +0.6 dB is run-to-run variation (different hardware and shuffling order). Treat differences of that size as noise.

### Against Tasks 1 and 2

| Dataset | Model | PSNR (dB) | Test CV accuracy | Held-out accuracy |
|---|---|---:|---:|---:|
| MNIST | PCA | 18.07 | 89.38% | 89.42% |
| MNIST | Single-layer AE | 20.21 | 88.89% | 89.41% |
| MNIST | Deep conv AE | 26.57 | 90.85% | 91.13% |
| CIFAR-10 | PCA | 21.80 | 29.02% | 29.74% |
| CIFAR-10 | Single-layer AE | 21.55 | 28.90% | 29.77% |
| CIFAR-10 | Deep conv AE | 22.47 | 29.89% | 30.36% |

## What stands out

On MNIST the reconstruction is much better: 8.5 dB above PCA and 6.4 dB above the single-layer autoencoder, roughly a sevenfold drop in per-image error. Accuracy moves only about 1.5 points, though. Most of what the extra depth buys is pixel fidelity, not class separation.

On CIFAR-10 the conv AE is ahead of PCA by 0.67 dB and about 0.6-0.9 points of accuracy. That is a real but small gap. All three methods stay near 30% accuracy, so the main limit is how little class information survives in 28 numbers that are trained only to reproduce grayscale pixels, not the encoder. Fixing the overfitting widened the gap over PCA from 0.29 dB to 0.67 dB, but it did not change that picture.

This is one seed per configuration, so gaps below about 0.5 dB or 1 point should not be over-read.
