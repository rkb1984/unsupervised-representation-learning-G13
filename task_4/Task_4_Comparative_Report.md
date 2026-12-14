# Task 4 - Comparative report: Unsupervised representation learning

**Group 13 | AIMLCZG533 | Assignment 1**

## Comparative analysis of representation learning

*AIMLCZG533 | Unsupervised Deep Learning | Assignment 1 | Group 13*

### Task 4: objective and scope

Compare the results obtained in Tasks 1-3 and share observations regarding the results (2 marks). The assignment also calls for a PDF report containing sample images generated in Tasks 1-3. This report compares PCA, a shallow autoencoder and a deep convolutional autoencoder, all with a 28-dimensional representation, on both datasets.

### Executive summary

At the same 28-dimensional bottleneck, the deep convolutional autoencoder gives the best reconstruction PSNR and the best classification accuracy on both datasets. Its advantage is large on MNIST (26.57 dB vs 18.07 dB for PCA; 90.85% test-feature CV accuracy) and small on grayscale CIFAR-10 (22.47 dB vs 21.80 dB; 29.89%). The single-layer autoencoder beats PCA on MNIST reconstruction but not on CIFAR-10. Across all three methods, better pixel fidelity buys much less class separation than one might expect, and on CIFAR-10 all methods stay near 30% accuracy. PCA remains a fast and competitive baseline.

### Experimental controls

| Setting | Common protocol |
| --- | --- |
| Datasets | MNIST and grayscale CIFAR-10; 10 classes each |
| Image representation | 28 x 28 x 1; normalized pixel intensities [0,1] |
| Available train / test | 50,000 / 10,000 per dataset |
| Latent dimension | 28 of 784 features; 28:1 dimension ratio |
| Random seed | 42 |
| Visual samples | 10 fixed test indices, shared across methods |
| Evaluation | Mean per-image PSNR; logistic regression; 5-fold CV |

MNIST uses a stratified 50,000-image subsample of its official 60,000-image training set. CIFAR-10 uses its official split; RGB is converted to grayscale and resized from 32 x 32 with antialiased bilinear interpolation. Both official test sets are preserved for scoring. Labels are not used in representation fitting, only stratified sampling and classifier training.

The dimensionality reduction is

$$
\frac{784-28}{784}\times100\% = 96.43\%,\qquad \frac{784}{28}=28.
$$

This reduction in the number of features is not a claim about stored bytes or deployed compression, since model parameters, numeric precision and metadata also matter.

## 1. Methods and model design

*Comparable latent size; different inductive biases and training budgets*

### Task 1 - Principal component analysis

PCA centers training vectors by their mean and uses the top 28 orthonormal principal directions from full SVD, without whitening. For the training matrix $X$ with $N=50{,}000$ rows, define the mean, centered matrix and sample covariance:

$$
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i,\qquad X_c=X-\mathbf{1}\mu^\top,\qquad
\Sigma=\frac{X_c^\top X_c}{N-1}.
$$

The principal directions satisfy

$$
\Sigma v_j=\lambda_j v_j,\qquad
\lambda_1\geq\lambda_2\geq\cdots\geq\lambda_{784}.
$$

Equivalently, full SVD gives $X_c=USV^\top$ and $\lambda_j=s_j^2/(N-1)$. With column-vector convention, set $W=[v_1,\ldots,v_{28}]\in\mathbb{R}^{784\times28}$, so $W^\top W=I_{28}$.

$$
z=W^\top(x-\mu),\qquad \hat{x}=Wz+\mu.
$$

The retained training variance is

$$
R_{28}=\frac{\sum_{j=1}^{28}\lambda_j}{\sum_{j=1}^{784}\lambda_j}.
$$

PCA minimizes squared reconstruction error for a linear rank-constrained training projection before clipping. Retained training variance: MNIST 71.63%; CIFAR-10 85.15%. Test reconstructions are clipped to [0,1] for the primary metric; raw PSNR is also retained.

### Task 2 - Single-layer autoencoder

The undercomplete dense model maps 784 -> 28 -> 784 with sigmoid activations at both bottleneck and output. The encoder and decoder weights are untied. It minimizes mean squared error (MSE) with Adam. For the sigmoid activation, encoder and decoder:

$$
\sigma(a)=\frac{1}{1+\exp(-a)},\qquad
z=\sigma(W_e x+b_e),\qquad
\hat{x}=\sigma(W_d z+b_d).
$$

Here $W_e\in\mathbb{R}^{28\times784}$ and $W_d\in\mathbb{R}^{784\times28}$. Its trainable parameter count is

$$
(784\times28+28)+(28\times784+784)=44{,}716.
$$

Nonlinearity can improve reconstruction over a linear subspace, but sigmoid saturation and limited depth can restrict optimization and expressiveness.

### Task 3 - Deep convolutional autoencoder

Six 3 x 3 encoder convolutions (32,32,64,64,128,128 channels), batch normalization and ReLU reduce spatial resolution 28 -> 14 -> 7. The 7 x 7 x 128 tensor is flattened into a linear Dense(28) code. The decoder projects the code back to 7 x 7 x 128, uses convolution and two stride-2 transposed convolutions, and finishes with a sigmoid image output. No skip connection bypasses the code. For a convolutional block, using the cross-correlation convention of deep learning libraries,

$$
a_{i,j,k}=b_k+\sum_{u,v,c}K_{u,v,c,k}\,X_{si+u-p,sj+v-p,c},
\qquad h_{i,j,k}=\mathrm{ReLU}(\mathrm{BN}(a_{i,j,k})).
$$

Here $s$ is stride, $p$ denotes padding offset, and convolutional biases are omitted in the batch-normalized blocks in the actual implementation. The encoder and decoder satisfy

$$
z=f_\theta(x)\in\mathbb{R}^{28},\qquad
\hat{x}=g_\phi(z)\in[0,1]^{28\times28\times1}.
$$

Both autoencoders minimize the mean squared reconstruction loss on their fitting subset:

$$
\mathcal{L}(\theta,\phi)=\frac{1}{N_{\mathrm{fit}}}
\sum_{i=1}^{N_{\mathrm{fit}}}\frac{1}{784}
\sum_{j=1}^{784}(x_{ij}-\hat{x}_{ij})^2.
$$

Model weights total 951,389 (937,309 trainable; 14,080 nontrainable); optimizer state is excluded.

| Hyperparameter | Shallow AE | Deep conv AE |
| --- | --- | --- |
| Loss / optimizer | MSE / Adam | MSE / Adam |
| Learning rate / batch | 0.003 / 64 | 0.001 / 128 |
| Epoch cap | 400 | 150 |
| Early stop patience | 30 | 20 |
| LR reduction patience / floor | 10 / 0.0001 | 8 / 0.00001 |
| Validation fraction | 10% of 50,000 | 10% of 50,000 |
| Training augmentation | none | horizontal flip (CIFAR-10 only) |

PCA fits on all 50,000 training images. Each AE optimizes on 45,000 and uses 5,000 for validation callbacks, then encodes all 50,000 for the held-out classifier. Different optimization budgets and validation handling limit causal attribution to architecture alone.

## 2. Evaluation and quantitative results

*Six dataset-model combinations, all 10,000 test images per dataset*

### Reconstruction and classification metrics

For each test image $i$, the mean squared error and peak signal-to-noise ratio are

$$
\mathrm{MSE}_i=\frac{1}{784}\sum_{j=1}^{784}(x_{ij}-\hat{x}_{ij})^2,
$$

$$
\mathrm{PSNR}_i=10\log_{10}\left(\frac{1}{\mathrm{MSE}_i}\right),
$$

since peak intensity is 1. The requested mean is

$$
\overline{\mathrm{PSNR}}=\frac{1}{10{,}000}\sum_{i=1}^{10{,}000}\mathrm{PSNR}_i.
$$

This is not the PSNR of pooled MSE:

$$
\mathrm{MSE}_{\mathrm{pooled}}=\frac{1}{10{,}000}\sum_{i=1}^{10{,}000}\mathrm{MSE}_i.
$$

Higher PSNR means lower geometric-mean pixel error. All six runs have zero exact (infinite-PSNR) reconstructions.

A fixed multinomial logistic regression probe uses StandardScaler inside each fold, L2 regularization ($C=1$), LBFGS and up to 2,000 iterations. With standardized code $\tilde z$ the predicted probabilities and class are

$$
\tilde z_j=\frac{z_j-m_j}{s_j},\qquad
p(y=k\mid \tilde z)=\frac{\exp(w_k^\top\tilde z+b_k)}{\sum_{\ell=0}^{9}\exp(w_\ell^\top\tilde z+b_\ell)},
$$

$$
\hat{y}={\mathrm{arg}\,\max}_{k\in\{0,\ldots,9\}}p(y=k\mid\tilde z).
$$

The scaler mean $m_j$ and standard deviation $s_j$ are estimated only on the classifier fitting subset (constant features use unit scale). For fold $f$, accuracy is $A_f=n_{\mathrm{correct},f}/n_f$. The reported mean and population standard deviation are

$$
\bar A=\frac{1}{5}\sum_{f=1}^{5} A_f,\qquad
\sigma_A=\sqrt{\frac{1}{5}\sum_{f=1}^{5}(A_f-\bar A)^2}.
$$

The tables express $\bar A$ as a percentage and $\sigma_A$ in percentage points. Test-feature CV uses five stratified shuffled folds (8,000 fit / 2,000 score per fold) of frozen test codes. Held-out accuracy fits the probe on 50,000 encoded training images, evaluates the 10,000 official test images, and is the separate out-of-sample classifier metric. Training-feature CV is supplementary and conditional on the pretrained encoder.

| Dataset / model | PSNR dB | Test MSE | CV mean % | SD pp | Held-out % |
| --- | --- | --- | --- | --- | --- |
| MNIST / PCA | 18.069 | 0.016998 | 89.38 | 0.674 | 89.42 |
| MNIST / shallow | 20.208 | 0.011202 | 88.89 | 0.779 | 89.41 |
| MNIST / deep | 26.572 | 0.002835 | 90.85 | 0.429 | 91.13 |
| CIFAR-10 / PCA | 21.801 | 0.007837 | 29.02 | 0.967 | 29.74 |
| CIFAR-10 / shallow | 21.549 | 0.008196 | 28.90 | 0.901 | 29.77 |
| CIFAR-10 / deep | 22.470 | 0.006797 | 29.89 | 0.800 | 30.36 |

### Fold-level scores (%), test-feature CV

| Dataset / model | F1 | F2 | F3 | F4 | F5 |
| --- | --- | --- | --- | --- | --- |
| MNIST / PCA | 90.10 | 89.75 | 88.30 | 88.90 | 89.85 |
| MNIST / shallow | 89.90 | 89.05 | 87.65 | 88.45 | 89.40 |
| MNIST / deep | 91.35 | 90.70 | 90.20 | 90.70 | 91.30 |
| CIFAR-10 / PCA | 29.75 | 27.35 | 30.15 | 29.10 | 28.75 |
| CIFAR-10 / shallow | 29.30 | 27.30 | 30.05 | 29.00 | 28.85 |
| CIFAR-10 / deep | 31.15 | 29.25 | 30.35 | 29.80 | 28.90 |

SD is the population standard deviation of the five fold scores (ddof=0), in percentage points. It is not a confidence interval and does not measure variability across independently trained encoders. Test-feature CV and held-out accuracy agree within about 0.6 pp for every model, so the CV protocol requested by the assignment gives the same ranking as an independent held-out test.

## 3. MNIST reconstruction samples

*The same ten randomly selected test images for all three methods; per-image PSNR under each reconstruction*

![MNIST: original, PCA, single-layer AE and deep conv AE reconstructions](figures/mnist_comparison_grid.png)

### Observation

PCA keeps digit identity but blurs strokes and leaves grey "ghosts" of other digits around them, because a reconstruction is a mean image plus a weighted sum of 28 global templates. The single-layer AE removes most of the background haze (its sigmoid output pushes the background to black) but strokes stay soft. The deep convolutional AE reproduces stroke thickness and endings closely: its per-image PSNR is 6-12 dB above PCA on every sample shown.

## 4. CIFAR-10 reconstruction samples

*The same ten randomly selected test images for all three methods; per-image PSNR under each reconstruction*

![CIFAR-10: original, PCA, single-layer AE and deep conv AE reconstructions](figures/cifar-10_comparison_grid.png)

### Observation

All three methods keep only coarse brightness, horizon lines and object silhouettes, and lose texture entirely. PCA and the single-layer AE look almost identical, which matches their PSNR (within 0.25 dB). The deep AE gives sharper, higher-contrast silhouettes (the automobiles and the ship hulls), but it also commits to a shape when unsure. In some frog and ship examples it produces a crisper but less faithful shape where PCA produces a blur. The ten examples illustrate behaviour; the quantitative results use all 10,000 test images.

The individual reconstruction figures from each notebook are in `task_1/figures/pca/`, `task_2/figures/single_layer_ae/` and `task_3/figures/deep_conv_ae/`.

## 5. Interpretation and computational trade-offs

*Reconstruction fidelity and discriminative usefulness are not equivalent*

### MNIST: nonlinear spatial representations help

The shallow AE improves PSNR by 2.14 dB over PCA but has 0.49 pp lower test CV accuracy. The deep AE improves PSNR by 8.50 dB over PCA and 6.36 dB over the shallow AE, with test CV gains of 1.47 and 1.96 pp. Relative to PCA, the deep AE lowers pooled test MSE by 83.3% (6.0 times lower). The 8.50 dB gap corresponds to a 7.1 times lower geometric-mean per-image MSE.

Two effects explain the ranking. First, PCA is the best *linear* 28-dimensional reconstruction but cannot exploit the fact that MNIST pixels are mostly exactly 0 or 1. The single-layer AE's sigmoid output can, which is why it beats PCA even though its encoder is a single projection. Second, convolutions reuse local stroke detectors across the image and the deep decoder can draw sharp edges, so the deep AE reconstructs far better. The objective rewards pixel similarity rather than label separation, though, so a 6-8 dB gain in fidelity buys only 1.5-2 pp of linear separability. Digit classes are already fairly linearly separable in a 28-dimensional PCA code (89%).

### CIFAR-10: a small but consistent gain from depth

The deep AE improves PSNR by 0.67 dB over PCA and 0.92 dB over the shallow AE. Its test CV gains are 0.87 and 0.99 pp, and its held-out gains are 0.62 and 0.59 pp. The shallow AE is 0.25 dB worse than PCA. With a single sigmoid layer it cannot beat the optimal linear subspace on natural images, where pixel values are rarely saturated.

All methods stay near 29-30% accuracy, far below what supervised models reach on CIFAR-10. The 28 numbers are trained to reproduce grayscale pixels, and most of the pixel variance in natural images is lighting, background and pose, not object class. Removing colour and downsizing to 28 x 28 remove further class cues. Within this setting, the deep AE's advantage is real but small: it is about the size of the fold-to-fold spread.

### Training adequacy

The epoch budgets were chosen so that each model reached convergence on held-out validation data, never on test data:

- **Single-layer AE.** Early stopping did not fire, but the learning rate reached its 1e-4 floor and validation MSE changed by less than 1e-4 over the last 200 epochs (MNIST 0.0119 → 0.0118, CIFAR-10 flat at 0.0083). A supplementary check (`task_2/results/activation_check.md`) found that ReLU, tanh and linear hidden units all reach the same validation MSE and land within 0.3 dB of the sigmoid result. So the Task 2 conclusions do not hinge on the activation function.
- **Deep conv AE.** A first run without augmentation overfitted on CIFAR-10. Validation MSE was best at epoch 21 (0.00741) and then rose while training MSE fell to 0.0060. Training on randomly mirrored images (CIFAR-10 only) removed the late rise: validation MSE settled at 0.00685 at epoch 47. This raised test PSNR from 22.09 to 22.47 dB and test CV accuracy from 29.18% to 29.89%. MNIST did not overfit and was trained without flips; it stopped at epoch 96 (best epoch 76, validation MSE 0.00289).

### Cost and convergence

| Method | MNIST time (s) | CIFAR time (s) | Epochs M / C | Hardware |
| --- | --- | --- | --- | --- |
| PCA | 5.88 | 9.23 | Not applicable | CPU |
| Shallow AE | 768.84 | 824.87 | 400 / 400 | Colab T4 GPU |
| Deep AE | 9,622.5 | 6,262.9 | 96 / 67 | CPU (4 cores) |

The deep model has about 21 times as many parameters as the shallow one. The timings were taken on different hardware, so they are not a controlled speed benchmark. On a T4 GPU the original deep AE run took 686 s (MNIST) and 356 s (CIFAR-10).

For a cheap, interpretable baseline, PCA is hard to beat, especially on CIFAR-10. For reconstruction fidelity at a fixed 28-dimensional budget, the deep convolutional AE is clearly the best choice on MNIST and modestly the best on CIFAR-10.

## 6. Limitations

- Each configuration was trained with one seed. Gaps below about 0.5 dB or 1 pp, which is all of the CIFAR-10 differences in accuracy, should be read as indicative rather than established.
- For the primary metric, PCA reconstructions are clipped to [0, 1]. This raises MNIST mean PSNR from 17.63 to 18.07 dB, because 34.5% of raw MNIST PCA pixel predictions fall outside the valid range (1.3% for CIFAR-10). Both autoencoders have sigmoid outputs and need no clipping. Both values are reported in the Task 1 notebook.
- The requested 5-fold CV is run on the encoded *test* set with a frozen encoder. It measures the linear separability of the test codes rather than end-to-end generalisation; the held-out accuracy (classifier trained on the encoded training set) is reported alongside it for that purpose.

## 7. Conclusion

At a fixed 28-dimensional code, a deep convolutional autoencoder learns a markedly better representation for reconstruction than PCA or a single-layer autoencoder, especially for structured images such as handwritten digits (+8.5 dB on MNIST). The gain in class separability is much smaller than the gain in fidelity (+1.5 pp on MNIST, +0.9 pp on CIFAR-10), because the reconstruction objective is indifferent to labels. A nonlinear single-layer autoencoder helps only where its output nonlinearity matches the data (saturated MNIST pixels) and is slightly worse than PCA on natural images. Grayscale CIFAR-10 remains hard for all three unsupervised 28-dimensional codes. Adequate training matters for a fair comparison: fixing the overfitting of the deep model on CIFAR-10 more than doubled its PSNR margin over PCA.

### Reproducibility

All notebooks, per-image PSNR files, fold-level scores and figures are in the repository (github.com/rkb1984/unsupervised-representation-learning-G13), under `task_1/` (PCA), `task_2/` (single-layer AE) and `task_3/` (deep conv AE). Every notebook uses seed 42, the same preprocessing code and the same ten sample test indices.

### References

Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning*. MIT Press, section 2.12 and chapter 14.

Keras dataset documentation (MNIST, CIFAR-10); scikit-learn documentation (PCA, LogisticRegression).

BITS Pilani AIMLCZG533 Unsupervised Deep Learning, course lectures on PCA and autoencoders.
