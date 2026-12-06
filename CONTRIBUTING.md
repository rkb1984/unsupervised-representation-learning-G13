# Contribution Guidelines

## Development Workflow

1. Create a feature or experiment branch from the latest main branch.
2. Implement and document the proposed changes.
3. Execute the relevant notebook in Google Colab.
4. Record experimental configurations and evaluation metrics.
5. Submit a pull request for peer review.
6. Merge changes after review and approval.

## Experimental Standards

All contributions must preserve the following baseline constraints:

- Image dimensions: 28 × 28 grayscale.
- Pixel intensity range: [0, 1].
- Training dataset size: 50,000 images per dataset.
- Test dataset size: 10,000 images per dataset.
- Latent representation size: 28.
- Fixed baseline random seed: 42.
- Consistent logistic regression evaluation methodology.
- Five-fold stratified cross-validation.
- No test-data leakage during representation learning or hyperparameter selection.

## Notebook Standards

Each notebook should contain:

- Experiment objectives.
- Mathematical explanations.
- Documented implementation.
- Model architecture and hyperparameters.
- Training and validation results.
- Reconstruction samples.
- Evaluation metrics.
- Interpretation of results.

## Pull Request Requirements

Each pull request should describe:

- Objective of the change.
- Files and components modified.
- Hyperparameters used.
- Previous and updated experimental results.
- Computational impact.
- Known limitations.

Do not submit fabricated or unverified experimental results.

## Data and Security

Do not commit raw datasets, API keys, credentials, personal information, private course materials or unnecessary model checkpoints.

All contributions must comply with applicable academic integrity requirements.
