import os
import scipy.io
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.amp import GradScaler
from torch.amp import autocast
from torch.nn.parallel import DataParallel
from metrics import HammingLoss, OneError, Coverage, RankingLoss, AveragePrecision
import torch.multiprocessing as mp
from aa_knn import AA_KNN
import argparse

mp.set_start_method('spawn', force=True)
torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(description="Selective Disambiguation and Ranking-Aware Distillation for Partial Multi-Label Learning")
    parser.add_argument('--em_max_iter', type=int, default=10, help='Max iterations for EM algorithm')
    parser.add_argument('--em_clean_ratio', type=float, default=0.8030091445732128, help='Clean sample ratio for EM algorithm')
    parser.add_argument('--alpha', type=float, default=0.40596959301373026, help='Weight factor for DPA loss')
    parser.add_argument('--kd_lambda', type=float, default=0.8865847086454307, help='Weight factor for variance distance')
    parser.add_argument('--ml_knn_k', type=int, default=6, help='Number of neighbors for AA-KNN')
    parser.add_argument('--temperature', type=float, default=5, help='Temperature for soft label generation')
    parser.add_argument('--batch_size', type=int, default=707, help='Batch size for data loader')
    parser.add_argument('--epochs', type=int, default=51, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001119384650438799, help='Learning rate for optimizer')
    parser.add_argument('--reg_lambda', type=float, default=0.009427797381280044, help='F-norm regularization coefficient')
    parser.add_argument('--inertia_alpha', type=float, default=0.5506305742764316, help='Inertia regularization parameter')
    parser.add_argument('--layer_sizes', type=str, default="1024,512,256", help='Network layer sizes, comma-separated')
    return parser.parse_args()


args = parse_args()


class MultiLabelModel(nn.Module):
    def __init__(self, input_dim, output_dim, layer_sizes=None):
        super(MultiLabelModel, self).__init__()
        if layer_sizes is None:
            if isinstance(args.layer_sizes, str):
                layer_sizes = [int(x) for x in args.layer_sizes.split(',')]
            else:
                layer_sizes = args.layer_sizes
        elif isinstance(layer_sizes, str):
            layer_sizes = [int(x) for x in layer_sizes.split(',')]

        layers = []
        prev_size = input_dim
        for size in layer_sizes:
            layers.append(nn.Linear(prev_size, size))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.LeakyReLU(negative_slope=0.01, inplace=True))
            layers.append(nn.Dropout(0.3))
            prev_size = size
        layers.append(nn.Linear(prev_size, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def em_sample_selection(data, partial_labels, device):
    n_samples, n_features = data.shape
    n_labels = partial_labels.shape[0]

    partial_labels = partial_labels.T

    confidence = np.zeros((n_samples, n_labels))
    clean_indices = []
    for i in range(n_samples):
        candidate_labels = np.where(partial_labels[i] == 1)[0]
        if len(candidate_labels) == 1:
            clean_indices.append(i)
            confidence[i, candidate_labels[0]] = 1
        else:
            confidence[i, candidate_labels] = 1 / len(candidate_labels)

    aa_knn = AA_KNN(k=args.ml_knn_k)
    aa_knn.fit(data, confidence)

    prev_confidence = confidence.copy()
    for iter in range(args.em_max_iter):
        for i in range(n_samples):
            if i in clean_indices:
                continue
            proba = aa_knn.predict(data[i].reshape(1, -1))[0]
            candidate_labels = np.where(partial_labels[i] == 1)[0]
            sum_proba = np.sum(proba[candidate_labels])
            if sum_proba > 0:
                confidence[i, candidate_labels] = proba[candidate_labels] / sum_proba
            else:
                confidence[i, candidate_labels] = 1 / len(candidate_labels)

        inertia_alpha = args.inertia_alpha
        confidence = (1 - inertia_alpha) * confidence + inertia_alpha * prev_confidence

        aa_knn.fit(data, confidence)

        delta = np.linalg.norm(confidence - prev_confidence)
        if delta < 1e-5:
            break
        prev_confidence = confidence.copy()

    sample_entropies = np.zeros(n_samples)
    for i in range(n_samples):
        candidate_indices = np.where(partial_labels[i] == 1)[0]
        if len(candidate_indices) > 0:
            sample_confidences = confidence[i, candidate_indices]

            if len(candidate_indices) == 1:
                sample_entropies[i] = 0
            else:
                normalized_conf = sample_confidences / np.sum(sample_confidences)
                normalized_conf = normalized_conf[normalized_conf > 1e-9]

                if len(normalized_conf) > 0:
                    entropy_val = -np.sum(normalized_conf * np.log2(normalized_conf))
                    max_entropy = np.log2(len(candidate_indices))
                    sample_entropies[i] = entropy_val / max_entropy if max_entropy > 0 else 0
                else:
                    sample_entropies[i] = 1.0
        else:
            sample_entropies[i] = 1.0

    entropy_threshold = np.quantile(sample_entropies, args.em_clean_ratio)
    clean_indices = np.where(sample_entropies <= entropy_threshold)[0]

    print(f"  Total samples: {n_samples}, Clean: {len(clean_indices)}, Noisy: {n_samples - len(clean_indices)}")

    confidence = confidence.T

    return clean_indices, confidence


def dpa_loss(outputs, true_dist):
    pred_dist = torch.softmax(outputs, dim=1)
    batch_size, num_labels = pred_dist.shape
    _, indices = torch.sort(pred_dist, dim=1, descending=True)
    ranks = torch.arange(1, num_labels + 1, dtype=torch.float32, device=outputs.device)
    batch_indices = torch.arange(batch_size, device=outputs.device).unsqueeze(1).expand_as(indices)
    sorted_true_dist = true_dist[batch_indices, indices]
    dpa = (1.0 / num_labels) * torch.sum(sorted_true_dist * ranks, dim=1)
    return -torch.mean(dpa)


def train_model(model, dataloader, criterion_kl, device, is_teacher=True, reg_lambda=1e-4):
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, steps_per_epoch=len(dataloader),
                                              epochs=args.epochs)
    scaler = GradScaler(device='cuda')
    best_loss = float('inf')
    patience = 3
    counter = 0

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            inputs, labels, true_dist = [b.to(device, non_blocking=True) for b in batch]
            if inputs.size(0) <= 1:
                continue
            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda'):
                outputs = model(inputs)
                log_pred_dist = torch.log_softmax(outputs, dim=1)
                if is_teacher:
                    kl_loss = criterion_kl(log_pred_dist, true_dist)
                    dpa_loss_value = dpa_loss(outputs, true_dist)
                    pred_dist = torch.softmax(outputs, dim=1)
                    var_loss = torch.mean(torch.abs(torch.var(true_dist, dim=1) - torch.var(pred_dist, dim=1)))
                    loss = kl_loss + args.alpha * dpa_loss_value + args.kd_lambda * var_loss
                else:
                    kl_loss = criterion_kl(log_pred_dist, true_dist)
                    reg_loss = 0.0
                    for param in model.parameters():
                        reg_loss += torch.norm(param, p=2) ** 2
                    loss = kl_loss + reg_lambda * reg_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()

        if len(dataloader) > 0:
            epoch_loss /= len(dataloader)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    break
    return model


def generate_soft_labels(teacher_model, noisy_data, noisy_partial, device):
    teacher_model.eval()
    with torch.no_grad():
        data_tensor = torch.FloatTensor(noisy_data).to(device)
        logits = teacher_model(data_tensor)
        soft_labels = torch.softmax(logits / args.temperature, dim=1)
        mask = torch.tensor(noisy_partial.T == 0, device=device)
        soft_labels[mask] = 0
        soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)
    return soft_labels.cpu().numpy()


def predict_labels(student_model, test_data, device):
    student_model.eval()
    with torch.no_grad():
        data_tensor = torch.FloatTensor(test_data).to(device)
        logits = student_model(data_tensor)
        outputs = torch.softmax(logits, dim=1).cpu().numpy()
        pred_labels = (outputs >= 0.1).astype(np.int32)
    return pred_labels, outputs


def calculate_evaluation_metrics(test_target, pred_labels, outputs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred_labels_tensor = torch.tensor(pred_labels, dtype=torch.float32, device=device)
    pred_labels_tensor[pred_labels_tensor == -1] = 0
    target_labels_tensor = torch.tensor(test_target, dtype=torch.float32, device=device)
    target_labels_tensor[target_labels_tensor == -1] = 0
    pred_scores_tensor = torch.tensor(outputs, dtype=torch.float32, device=device)
    return (
        HammingLoss(pred_labels_tensor, target_labels_tensor.T),
        RankingLoss(pred_scores_tensor, target_labels_tensor.T),
        OneError(pred_scores_tensor, target_labels_tensor.T),
        Coverage(pred_scores_tensor, target_labels_tensor.T),
        AveragePrecision(pred_scores_tensor, target_labels_tensor.T)
    )


def load_mat_files(data_folder):
    mat_files = [f for f in os.listdir(data_folder) if f.endswith('.mat')]
    datasets = []
    for mat_file in mat_files:
        mat_path = os.path.join(data_folder, mat_file)
        data = scipy.io.loadmat(mat_path)
        datasets.append({
            'data': data['data'],
            'target': data['target'],
            'candidate_labels': data['candidate_labels'],
            'file_name': mat_file,
            'folder_name': mat_file[:-4]
        })
        print(f"Loaded: {mat_file}")
    return datasets


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")

    data_folder = 'data'
    datasets = load_mat_files(data_folder)
    if not datasets:
        print(f"Error: No .mat files found in '{data_folder}'. Please check the path.")
        return

    for dataset_idx, dataset in enumerate(datasets):
        X, partial_labels, true_labels = dataset['data'], dataset['candidate_labels'], dataset['target']
        dataset_name, folder_name = dataset['file_name'], dataset['folder_name']

        if X.shape[0] != partial_labels.shape[1]:
            if X.shape[1] == partial_labels.shape[1] and X.shape[0] != partial_labels.shape[1]:
                print(f"Dataset {dataset_name}: X shape {X.shape} suggests (d,N). Transposing X to (N,d).")
                X = X.T
            else:
                print(f"Dataset {dataset_name}: X shape {X.shape} and partial_labels shape {partial_labels.shape} are inconsistent. Skipping.")
                continue

        num_original_samples = X.shape[0]
        has_any_candidate_label = np.any(partial_labels == 1, axis=0)

        if not np.all(has_any_candidate_label):
            X = X[has_any_candidate_label, :]
            partial_labels = partial_labels[:, has_any_candidate_label]
            true_labels = true_labels[:, has_any_candidate_label]
            num_filtered_samples = X.shape[0]
            print(f"Dataset {dataset_name}: Removed {num_original_samples - num_filtered_samples} of {num_original_samples} samples with no candidate labels. Remaining: {num_filtered_samples}")

        if X.shape[0] == 0:
            print(f"Dataset {dataset_name}: No samples remaining after filtering. Skipping.")
            continue

        os.makedirs(f"results/{folder_name}", exist_ok=True)
        params_str = ", ".join([f"{k}={v}" for k, v in vars(args).items()])
        print(f"\n{'='*80}")
        print(f"Dataset {dataset_idx}: Processing {dataset_name}")
        print(f"Parameters: {params_str}")
        print(f"{'='*80}")

        X_std = StandardScaler().fit_transform(X)

        kf = KFold(n_splits=10, shuffle=True, random_state=2025)
        fold_metrics = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X_std)):
            print(f"\n--- Fold {fold + 1}/10 ---")
            train_data, test_data = X_std[train_idx], X_std[test_idx]
            train_partial, test_target = partial_labels[:, train_idx], true_labels[:, test_idx]

            clean_indices, confidence = em_sample_selection(train_data, train_partial, device)
            clean_data, clean_labels = train_data[clean_indices], confidence[:, clean_indices].T
            noisy_mask = ~np.isin(np.arange(len(train_data)), clean_indices)
            noisy_data, noisy_partial = train_data[noisy_mask], train_partial[:, noisy_mask]
            noisy_true_dist = confidence[:, noisy_mask].T

            if len(clean_data) == 0 or len(noisy_data) == 0:
                print(f"  Fold {fold + 1}: No clean or noisy data available. Skipping.")
                continue

            teacher_model = DataParallel(MultiLabelModel(X_std.shape[1], partial_labels.shape[0], args.layer_sizes)).to(device)
            teacher_model.apply(init_weights)
            train_loader = DataLoader(
                TensorDataset(torch.FloatTensor(clean_data), torch.FloatTensor(clean_labels),
                              torch.FloatTensor(clean_labels)),
                batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False
            )
            teacher_model = train_model(teacher_model, train_loader, nn.KLDivLoss(reduction='batchmean'), device, True)
            soft_labels = generate_soft_labels(teacher_model, noisy_data, noisy_partial, device)

            student_model = DataParallel(MultiLabelModel(X_std.shape[1], partial_labels.shape[0], args.layer_sizes)).to(device)
            student_model.apply(init_weights)
            all_data = np.vstack((clean_data, noisy_data))
            all_labels = np.vstack((clean_labels, soft_labels))
            all_true_dist = np.vstack((clean_labels, noisy_true_dist))
            train_loader = DataLoader(
                TensorDataset(torch.FloatTensor(all_data), torch.FloatTensor(all_labels),
                              torch.FloatTensor(all_true_dist)),
                batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False
            )
            student_model = train_model(student_model, train_loader, nn.KLDivLoss(reduction='batchmean'), device, False, args.reg_lambda)

            pred_labels, outputs = predict_labels(student_model, test_data, device)
            scipy.io.savemat(f"results/{folder_name}/fold{fold + 1}.mat",
                             {'test_target': test_target, 'pred_labels': pred_labels, 'outputs': outputs})
            metrics = calculate_evaluation_metrics(test_target, pred_labels, outputs)
            fold_metrics.append(metrics)
            print(f"  HammingLoss: {metrics[0]:.4f}  RankingLoss: {metrics[1]:.4f}  "
                  f"OneError: {metrics[2]:.4f}  Coverage: {metrics[3]:.4f}  AveragePrecision: {metrics[4]:.4f}")

        if fold_metrics:
            mean_metrics = np.mean(fold_metrics, axis=0)
            std_metrics = np.std(fold_metrics, axis=0)
            metric_names = ['HammingLoss', 'RankingLoss', 'OneError', 'Coverage', 'AveragePrecision']

            print(f"\n{'='*80}")
            print(f"Results for {dataset_name} (10-fold cross-validation)")
            print(f"{'='*80}")
            print(f"{'Metric':<20} {'Mean':>10} {'Std':>10}")
            print(f"{'-'*40}")
            for name, mean, std in zip(metric_names, mean_metrics, std_metrics):
                print(f"{name:<20} {mean:>10.4f} {std:>10.4f}")
            print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
