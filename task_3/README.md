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

MSE rather than binary cross-entropy because PSNR is computed from MSE, so the thing being optimised and the thing being reported agree.

Early stopping and the learning rate schedule both watch the validation split, which is carved out of the training images. The test set is used once, at the end, for the final numbers.

## Results

Run on a Colab T4.

| | MNIST | CIFAR-10 |
|---|---:|---:|
| Average per-image PSNR (dB) | 25.95 | 22.09 |
| Test CV accuracy (5-fold) | 90.99% | 29.18% |
| Test CV standard deviation | 0.73 pp | 0.86 pp |
| Held-out test accuracy | 90.88% | 29.86% |
| Training-feature CV accuracy | 90.48% | 29.75% |
| Best validation MSE | 0.00332 | 0.00741 |
| Epochs trained | 74 | 41 |
| Training time (s) | 686 | 356 |

Early stopping fired at 74 and 41 epochs, so the 150 cap never came into play. Task 2 by comparison used all 400 of its epochs and was still creeping downwards.

### Against Tasks 1 and 2

| Dataset | Model | PSNR (dB) | Test CV accuracy | Held-out accuracy |
|---|---|---:|---:|---:|
| MNIST | PCA | 18.07 | 89.38% | 89.42% |
| MNIST | Single-layer AE | 20.21 | 88.89% | 89.41% |
| MNIST | Deep conv AE | 25.95 | 90.99% | 90.88% |
| CIFAR-10 | PCA | 21.80 | 29.02% | 29.74% |
| CIFAR-10 | Single-layer AE | 21.55 | 28.90% | 29.77% |
| CIFAR-10 | Deep conv AE | 22.09 | 29.18% | 29.86% |

### Five folds on the encoded test data

| Dataset | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 92.05% | 91.05% | 89.90% | 90.55% | 91.40% | 90.99% |
| CIFAR-10 | 30.25% | 27.95% | 30.00% | 29.15% | 28.55% | 29.18% |

## What stands out

On MNIST the reconstruction is much better: 7.9 dB above PCA and 5.7 dB above the single-layer autoencoder, which is roughly an eightfold drop in pixel error. The figures show it plainly, since the Task 2 digits come back blurred and these come back sharp. Accuracy only moves 1.6 points though. So most of what the extra depth buys is fidelity, not class separation, which is the same point the Task 1 README makes about explained variance and accuracy not tracking each other.

CIFAR-10 hardly moves at all, 0.29 dB and 0.16 points over PCA. Looking at the reconstructions, the model gets the rough silhouette (a car-ish blob, a hull against a horizon) and loses every texture. With PCA, a one-layer autoencoder and a 950k-parameter conv net all landing within half a point of 29%, the thing holding CIFAR-10 back looks like the 28-dimensional bottleneck itself and not the encoder. Dropping colour first probably does not help either.

Worth keeping in mind that this is one seed, so the small CIFAR-10 gaps are not worth much.
