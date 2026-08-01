import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from baseline_lstm_marble import LSTMClassifier
from har_transformer_marble import HARTransformer

DATA_DIR = "../data/processed"
N_FOLDS = 5
EPOCHS = 30
BATCH_SIZE = 16
HIDDEN_SIZE = 64
LR = 1e-3


def load_full_dataset():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")

    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    return X, y


def train_and_eval_one_fold(model, X_tr, y_tr, X_te, y_te, device):
    train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                              torch.tensor(y_tr, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_te, dtype=torch.float32),
                             torch.tensor(y_te, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    return acc, f1


def run_cross_validation(model_name, model_builder, X, y, device):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    accs, f1s = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        mean, std = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-8
        X_tr_norm = (X_tr - mean) / std
        X_te_norm = (X_te - mean) / std

        model = model_builder().to(device)
        acc, f1 = train_and_eval_one_fold(model, X_tr_norm, y_tr, X_te_norm, y_te, device)
        accs.append(acc)
        f1s.append(f1)
        print(f"  {model_name} fold {fold_idx}/{N_FOLDS}: accuracy={acc:.4f}, F1={f1:.4f}")

    mean_acc, std_acc = np.mean(accs), np.std(accs)
    mean_f1, std_f1 = np.mean(f1s), np.std(f1s)
    print(f"{model_name} CROSS-VALIDATED RESULT -> "
          f"Accuracy: {mean_acc:.4f} (+/- {std_acc:.4f}) | "
          f"F1: {mean_f1:.4f} (+/- {std_f1:.4f})\n")
    return mean_acc, std_acc, mean_f1, std_f1


def main():
    X, y = load_full_dataset()
    num_classes = int(y.max() + 1)
    n_features = X.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loaded {len(X)} total samples, {num_classes} classes, {n_features} features")
    print(f"Running {N_FOLDS}-fold cross-validation...\n")

    results = {}

    print("=== Baseline LSTM ===")
    results["LSTM"] = run_cross_validation(
        "LSTM",
        lambda: LSTMClassifier(n_features, HIDDEN_SIZE, num_classes),
        X, y, device
    )
    print("=== HAR-Transformer ===")
    results["HAR-Transformer"] = run_cross_validation(
        "HAR-Transformer",
        lambda: HARTransformer(n_features, num_classes),
        X, y, device
    )
    print("\n===== FINAL SUMMARY (5-fold cross-validated) =====")
    with open("../results/cross_validation_summary.txt", "w") as f:
        f.write("Model, Accuracy, Accuracy_Std, F1, F1_Std\n")
        for name, (acc, acc_std, f1, f1_std) in results.items():
            line = f"{name}: Accuracy={acc:.4f} (+/-{acc_std:.4f}), F1={f1:.4f} (+/-{f1_std:.4f})"
            print(line)
            f.write(line + "\n")

    print("\nSaved to ../results/cross_validation_summary.txt")


if __name__ == "__main__":
    main()