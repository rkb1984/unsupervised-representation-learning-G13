# Task 4 - Comparative report: Unsupervised representation learning

**Group 13 | AIMLCZG533 | Assignment 1**

## Comparative analysis of representation learning

*AIMLCZG533 | Unsupervised Deep Learning | Assignment 1 | Group 13*

### Task 4: objective and scope

Compare the results obtained in Tasks 1-3 and share observations regarding the results (2 marks). The assignment also calls for a PDF report containing sample images generated in Tasks 1-3. This report compares PCA, a shallow autoencoder and a deep convolutional autoencoder using committed experimental outputs, not newly trained models.

### Executive summary

At the same 28-dimensional bottleneck, the deep convolutional autoencoder gives the highest observed reconstruction PSNR and classification accuracy on both datasets. Its advantage is substantial on MNIST (25.95 dB, 90.99% test-feature CV) but marginal on grayscale CIFAR-10 (22.09 dB, 29.18%). PCA remains a fast, competitive baseline, particularly for CIFAR-10. Better pixel fidelity does not necessarily imply better class separation.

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

PCA fits on all 50,000 training images. Each AE optimizes on 45,000 and uses 5,000 for validation callbacks, then encodes all 50,000 for the held-out classifier. Different optimization budgets and validation handling limit causal attribution to architecture alone.

## 2. Evaluation and quantitative results

*Six dataset-model combinations; actual committed measurements*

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
| MNIST / deep | 25.950 | 0.003246 | 90.99 | 0.732 | 90.88 |
| CIFAR-10 / PCA | 21.801 | 0.007837 | 29.02 | 0.967 | 29.74 |
| CIFAR-10 / shallow | 21.549 | 0.008196 | 28.90 | 0.901 | 29.77 |
| CIFAR-10 / deep | 22.086 | 0.007374 | 29.18 | 0.863 | 29.86 |

### Fold-level scores (%), test-feature CV

| Dataset / model | F1 | F2 | F3 | F4 | F5 |
| --- | --- | --- | --- | --- | --- |
| MNIST / PCA | 90.10 | 89.75 | 88.30 | 88.90 | 89.85 |
| MNIST / shallow | 89.90 | 89.05 | 87.65 | 88.45 | 89.40 |
| MNIST / deep | 92.05 | 91.05 | 89.90 | 90.55 | 91.40 |
| CIFAR-10 / PCA | 29.75 | 27.35 | 30.15 | 29.10 | 28.75 |
| CIFAR-10 / shallow | 29.30 | 27.30 | 30.05 | 29.00 | 28.85 |
| CIFAR-10 / deep | 30.25 | 27.95 | 30.00 | 29.15 | 28.55 |

SD is the population standard deviation of the five fold scores (ddof=0), in percentage points, not a confidence interval or a measure of variability across independently trained encoders. The earlier report records a reconciliation of all six mean PSNR values from 60,000 individual records and all six CV means and SDs from 30 fold scores. The current revision cross-checks the summary metrics against the committed CSVs and the Task 2 and Task 3 fold tables; no models were retrained.

## 3. MNIST reconstruction samples

*Original committed figures; the same ten test examples for all three methods*

![mnist - PCA reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/258527b8376ce6df97ba843ce6057bb337cf38ee/figures/mnist_reconstructions.png)

*Original Task 1 figure; blob 957d4b5a86bda000f8192fd3341a5767f01ef7fc.*

![mnist - Single-layer AE reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/762f53d56d30c06da756664671360a476cebebd6/task_2/figures/single_layer_ae/mnist_reconstructions.png)

*Original Task 2 figure; blob 1a2b9246ba4ce595c3c55a5018aa512a939315e1.*

![mnist - Deep convolutional AE reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/be8499a4cbe0879b0636b1326a7ef758edde7404/task_3/figures/deep_conv_ae/mnist_reconstructions.png)

*Original Task 3 figure; blob 86639587ff88e7cf20aad732f692ec65903ce09c.*

### Observation

PCA retains digit identity but often blurs strokes or adds faint artifacts. The shallow AE improves several outlines, while the deep model gives visibly sharper stroke boundaries, especially for the zeros, twos and sevens. The originals are the upper rows and reconstructions the lower rows. Source plots contain some cramped per-image PSNR labels; dataset-level scores are given above.

## 4. CIFAR-10 reconstruction samples

*Original committed figures; the same ten test examples for all three methods*

![cifar-10 - PCA reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/258527b8376ce6df97ba843ce6057bb337cf38ee/figures/cifar-10_reconstructions.png)

*Original Task 1 figure; blob 8d9fbbcdac2c372268f0133a2c76c4746713597d.*

![cifar-10 - Single-layer AE reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/762f53d56d30c06da756664671360a476cebebd6/task_2/figures/single_layer_ae/cifar-10_reconstructions.png)

*Original Task 2 figure; blob 595e7214783847afb6dfa2c3085c308550f8aaa9.*

![cifar-10 - Deep convolutional AE reconstruction](https://raw.githubusercontent.com/rkb1984/unsupervised-representation-learning-G13/be8499a4cbe0879b0636b1326a7ef758edde7404/task_3/figures/deep_conv_ae/cifar-10_reconstructions.png)

*Original Task 3 figure; blob bfd4924074cc05dbd9f87407dc3d80903670b929.*

### Observation

All methods preserve coarse brightness, silhouettes and broad background regions but lose textures and fine object details. Deep convolution improves some automobile shapes, yet frogs and ships remain difficult to distinguish. The ten examples illustrate behavior rather than representing a balanced class sample; quantitative results use all 10,000 test images.

## 5. Interpretation and computational trade-offs

*Reconstruction fidelity and discriminative usefulness are not equivalent*

### MNIST: nonlinear spatial representations help

Shallow AE improves PSNR by 2.139 dB over PCA but reduces test CV accuracy by 0.49 percentage points. Deep AE improves PSNR by 7.882 dB over PCA and 5.743 dB over shallow AE, with test CV gains of 1.61 and 2.10 pp respectively. Relative to PCA, deep AE reduces pooled test MSE by 80.9% (5.24 times lower); the 7.882 dB difference corresponds to 6.14 times lower geometric-mean per-image MSE. These are different error summaries.

Convolutions reuse local filters and model spatial stroke structure. This is a plausible explanation for the improved digit reconstruction. The unsupervised loss rewards pixel similarity rather than label separation, so large fidelity gains need not yield equally large classifier gains.

### CIFAR-10: no decisive architecture winner

The deep AE improves PSNR by only 0.285 dB over PCA and 0.537 dB over shallow AE. Test CV gains are 0.16 and 0.28 pp; held-out gains are 0.12 and 0.09 pp. The shallow model is 0.252 dB worse than PCA. These differences are small relative to fold variation, and all methods are near 29% rather than approaching a strong classifier. Removal of color, resizing, scene complexity and the 28-dimensional bottleneck are plausible contributors, not established causal explanations.

### Cost and convergence

| Method | MNIST time (s) | CIFAR time (s) | Epochs M / C |
| --- | --- | --- | --- |
| PCA | 5.88 | 9.23 | Not applicable |
| Shallow AE | 768.84 | 824.87 | 400 / 400 |
| Deep AE | 686.10 | 355.82 | 74 / 41 |

Deep AE best validation MSE occurs at epochs 54 (0.003315) and 21 (0.007408), with early stopping after 20 further epochs. Shallow AE best validation MSE is 0.011801 and 0.008260; its runs reach the 400-epoch cap. The deep model has about 21.3 times as many model parameters as the shallow model, yet fewer epochs and lower recorded fit times. PCA timing includes fit_transform; AE timing includes model.fit. CPU/GPU, versions and timing boundaries differ, so these are not controlled speed benchmarks.

For a low-cost linear baseline, PCA is attractive. For MNIST fidelity under the given dimensionality, the deep AE is the strongest observed choice. For grayscale CIFAR-10, the extra model complexity is difficult to justify using these metrics alone.

## 6. Peer review and reproducibility

*Static review of Tasks 2 and 3; evidence limitations and follow-up actions*

### Task 2 review

Architecture, MSE training, preprocessing, latent-shape checks, per-image PSNR, and scaler-inside-CV pipeline are consistent with the current project protocol. Eight code cells have stored execution counts and no error outputs. The main concern is tuning provenance: the markdown describes changing batch size, learning rate and epochs after an earlier PSNR below PCA. Confirm whether that comparison used validation images only. If official test data influenced tuning, the held-out metric is at risk of optimistic bias; rerun with a locked validation-only protocol. Export epoch histories and MNIST training indices for exact auditability.

### Task 3 review

The encoder output is explicitly 28-dimensional and the decoder is driven only by that code. Nine code cells have stored execution counts and no error outputs. Validation callbacks, PSNR, classifier and exports are implemented consistently. The latent-space PCA projection and interpolated images are useful qualitative diagnostics, not classifier inputs or evidence of disentanglement. Interpolation endpoints are not asserted to be different classes. Keep that wording conditional; do not infer generalization from a single interpolation.

### Cross-task comparability and further work

All three branches commit the identical test_sample_indices.npy blob. Tasks 1 and 3 also commit identical MNIST training-index blobs; Task 2 uses the same selection code and seed but does not export the indices. Environments agree on Python 3.13.18, NumPy 2.4.6, TensorFlow 2.21.0, scikit-learn 1.6.1 and pandas 2.2.3; Keras is 3.13.2 for PCA and 3.15.1 for both AEs. GPU kernels are not explicitly deterministic.

PCA clipping improves MNIST mean PSNR from 17.628 to 18.069 dB; 34.50% of raw MNIST PCA pixel predictions and 1.32% of CIFAR predictions fall outside [0,1]. Both AEs have bounded sigmoid outputs. Clipping is a fair image-range convention but changes the raw linear reconstruction metric. Report both to avoid hiding that distinction.

The earlier review reports that the six per-image files each contain 10,000 unique finite records. The current revision does not independently repeat that per-image audit. No new training or independent reproduction of model weights was performed. Repeat multiple encoder seeds, use matched compute budgets, report paired image-level errors and classifier predictions, and consider a controlled latent-size/color ablation before claiming causal superiority. Training-feature CV is not end-to-end CV because the encoder was fitted before folds.

## 7. Conclusion and evidence register

*Submission checklist and immutable source locations*

### Conclusion

The experiments show that nonlinear convolutional representations can substantially improve reconstruction at fixed dimensionality, especially for structured digit images. MNIST's deep AE improves both metrics, but the shallow AE demonstrates that reconstruction and classification can move in opposite directions. On grayscale CIFAR-10, all three methods remain close; the results favor neither a general superiority claim nor an assertion that the bottleneck alone causes poor classification. PCA is a useful baseline for compute efficiency and interpretability.

### Task 4 completion checklist

| Requirement | Evidence |
| --- | --- |
| Compare Tasks 1-3 | Methods, common protocol, quantitative tables |
| Observations | Dataset-specific interpretation and trade-offs |
| Sample images from Tasks 1-3 | Six original reconstruction grids in Sections 3-4 |
| PDF report | Existing Task_4_Comparative_Report.pdf; regenerate from this revised Markdown before submission |
| Three notebooks submitted separately | Source branches below; group submission still pending |

### Repository provenance

Repository: github.com/rkb1984/unsupervised-representation-learning-G13. The report uses immutable source commit snapshots, rather than assuming all tasks were merged into main.

Task 1 (PCA): 258527b8376ce6df97ba843ce6057bb337cf38ee. Metrics and folds: results/task_1/task_1_metrics.csv and task_1_cv_folds.csv. Per-image PSNR files and environment.json are in the same directory. Reconstruction figures: figures/.

Task 2 (Single-layer AE): 762f53d56d30c06da756664671360a476cebebd6. Metrics and folds: task_2/results/task_2_metrics.csv and task_2_cv_folds.csv. Per-image PSNR files and environment.json are in the same directory. Reconstruction figures: task_2/figures/single_layer_ae/.

Task 3 (Deep convolutional AE): be8499a4cbe0879b0636b1326a7ef758edde7404. Metrics and folds: task_3/results/task_3_metrics.csv and task_3_cv_folds.csv. Per-image PSNR files and environment.json are in the same directory. Reconstruction figures: task_3/figures/deep_conv_ae/.

### References

Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press, sections 2.12 and chapter 14. https://www.deeplearningbook.org/

Keras dataset documentation: keras.io/api/datasets/mnist/ and keras.io/api/datasets/cifar10/. Scikit-learn PCA and LogisticRegression documentation: scikit-learn.org/stable/.

Course: BITS Pilani AIMLCZG533, Assignment 1. Task 4 wording and submission requirement were recovered from the group's earlier supplied instructions; the original professor document was not independently reopened during this review. Confirm any additional formatting or rubric constraints before final submission.

### Revision note

Mathematical expressions use LaTeX display and inline math; upright metric names use the standard math roman command rather than the operatorname macro rejected by the GitHub renderer. The recorded results and original reconstruction figure links are preserved. The existing PDF is from the previous revision and has not been regenerated. This revision is a static review of notebook code and committed results, not a fresh training run.

## Source links

- [Task 1 source snapshot](https://github.com/rkb1984/unsupervised-representation-learning-G13/tree/258527b8376ce6df97ba843ce6057bb337cf38ee)
- [Task 2 source snapshot](https://github.com/rkb1984/unsupervised-representation-learning-G13/tree/762f53d56d30c06da756664671360a476cebebd6)
- [Task 3 source snapshot](https://github.com/rkb1984/unsupervised-representation-learning-G13/tree/be8499a4cbe0879b0636b1326a7ef758edde7404)
