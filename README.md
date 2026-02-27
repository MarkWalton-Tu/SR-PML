# SR-PML: Selective Disambiguation and Ranking-Aware Distillation for Partial Multi-Label Learning

This repository provides the implementation of **SR-PML**, a method for partial multi-label learning that leverages EM-based sample selection with entropy-guided confidence estimation and a teacher-student knowledge distillation framework.

## Overview

In partial multi-label learning (PML), each training instance is associated with a candidate label set that contains both ground-truth labels and irrelevant noisy labels. SR-PML addresses this problem through the following pipeline:

1. **EM-based Sample Selection**: An iterative EM algorithm utilizing AA-KNN (Adaptive Aggregation K-Nearest Neighbors) estimates label confidence for each sample. Samples are then split into clean and noisy subsets based on normalized Shannon entropy of confidence distributions.

2. **Teacher Model Training**: A multi-label neural network is trained on the clean subset using a composite loss function consisting of KL divergence, a Discriminative Partial Alignment (DPA) loss, and a variance distance regularizer.

3. **Soft Label Generation**: The trained teacher model generates temperature-scaled soft labels for the noisy subset, which are masked by candidate label sets and re-normalized.

4. **Student Model Training**: A student model is trained on the combined clean and soft-labeled noisy data using KL divergence with Frobenius norm regularization.

## Project Structure

```
.
├── main.py          # Main entry point with training pipeline
├── aa_knn.py        # Adaptive Aggregation KNN implementation
├── metrics.py       # Multi-label evaluation metrics
├── data/            # Directory for .mat dataset files
│   └── mirflickr.mat
└── README.md
```

## Requirements

- Python >= 3.8
- PyTorch >= 2.0
- NumPy
- SciPy
- scikit-learn

Install dependencies:

```bash
pip install torch numpy scipy scikit-learn
```

## Dataset Format

Place `.mat` files in the `data/` directory. Each `.mat` file must contain:

- `data`: Feature matrix of shape `(n_samples, n_features)` or `(n_features, n_samples)`
- `target`: Ground-truth label matrix of shape `(n_labels, n_samples)`
- `candidate_labels`: Candidate (partial) label matrix of shape `(n_labels, n_samples)`

## Quick Start

### Running with the MIRFlickr dataset

```bash
python main.py \
    --em_max_iter 10 \
    --em_clean_ratio 0.8030091445732128 \
    --alpha 0.40596959301373026 \
    --kd_lambda 0.8865847086454307 \
    --ml_knn_k 6 \
    --temperature 5 \
    --batch_size 707 \
    --epochs 51 \
    --learning_rate 0.001119384650438799 \
    --reg_lambda 0.009427797381280044 \
    --inertia_alpha 0.5506305742764316 \
    --layer_sizes 1024,512,256
```

Or simply run with default parameters (which are tuned for MIRFlickr):

```bash
python main.py
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--em_max_iter` | 10 | Max iterations for the EM algorithm |
| `--em_clean_ratio` | 0.803 | Quantile threshold for clean sample selection |
| `--alpha` | 0.406 | Weight for DPA loss in teacher training |
| `--kd_lambda` | 0.887 | Weight for variance distance regularization |
| `--ml_knn_k` | 6 | Number of neighbors in AA-KNN |
| `--temperature` | 5 | Temperature for soft label generation |
| `--batch_size` | 707 | Training batch size |
| `--epochs` | 51 | Number of training epochs |
| `--learning_rate` | 0.00112 | Learning rate for AdamW optimizer |
| `--reg_lambda` | 0.00943 | F-norm regularization coefficient for student |
| `--inertia_alpha` | 0.551 | Inertia regularization in EM confidence update |
| `--layer_sizes` | 1024,512,256 | Hidden layer dimensions (comma-separated) |

## Evaluation Metrics

The model is evaluated using 10-fold cross-validation with the following multi-label metrics:

- **Hamming Loss** ↓
- **Ranking Loss** ↓
- **One Error** ↓
- **Coverage** ↓
- **Average Precision** ↑

Results are printed to the console after all folds complete.

## Output

Per-fold prediction results are saved as `.mat` files in the `results/<dataset_name>/` directory, containing:

- `test_target`: Ground-truth labels for test samples
- `pred_labels`: Predicted binary labels
- `outputs`: Predicted score distributions
