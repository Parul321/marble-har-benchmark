"""
cross_validate.py
-------------------
Runs 5-fold cross-validation on all models, using ALL 120 samples.
Gives a much more trustworthy accuracy number than a single train/test split.
Run: python cross_validate.py
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from baseline_lstm_marble import LSTMClassifier
from har_transformer_marble import HARTransformer
from tranhar_marble import TranHAR
from cnnbigru_marble import CNNBiGRUTransformer
from mamba_marble import MambaHAR
from twobranch_marble import TwoBranchHAR

DATA_DIR = "../data/processed"
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-3
N_SPLITS = 5
SEED = 42
HIDDEN_SIZE = 64

def load_full_data():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    return X, y


def make_model(name, n_features, num_classes):
    if name == "LSTM":
        return LSTMClassifier(n_features, HIDDEN_SIZE, num_classes)
    if name == "HAR-Transformer":
        return HARTransformer(n_features, num_classes)
    if name == "TranHAR":
        return TranHAR(n_features, num_classes)
    if name == "CNN-BiGRU-Transformer":
        return CNNBiGRUTransformer(n_features, num_classes)
    if name == "Mamba-HAR":
        return MambaHAR(n_features, num_classes)
    if name == "Two-Branch":
        return TwoBranchHAR(n_features, num_classes)
    raise ValueError(f"Unknown model: {name}")


def train_and_eval_fold(model_name, X_train, y_train, X_test, y_test,
                         n_features, num_classes, device):
    model = make_model(model_name, n_features, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    Xtr = torch.tensor(X_train, dtype=torch.float32).to(device)
    ytr = torch.tensor(y_train, dtype=torch.long).to(device)
    Xte = torch.tensor(X_test, dtype=torch.float32).to(device)

    n = Xtr.shape[0]
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb, yb = Xtr[idx], ytr[idx]
            optimizer.zero_grad()
            out = model(xb)
            logits = out[0] if isinstance(out, tuple) else out
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        out = model(Xte)
        logits = out[0] if isinstance(out, tuple) else out
        preds = logits.argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    return acc, f1


def main():
    X, y = load_full_data()
    num_classes = int(y.max() + 1)
    n_features = X.shape[1]

    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {N_SPLITS}-fold CV on device: {device}")
    print(f"Total samples: {len(y)}, Classes: {num_classes}, Feature dim: {n_features}\n")

    model_names = [
        "LSTM",
        "HAR-Transformer",
        "TranHAR",
        "CNN-BiGRU-Transformer",
        "Mamba-HAR",
        "Two-Branch",
    ]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    results = {name: {"acc": [], "f1": []} for name in model_names}

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"--- Fold {fold}/{N_SPLITS} ---")
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        for name in model_names:
            acc, f1 = train_and_eval_fold(name, X_tr, y_tr, X_te, y_te,
                                           n_features, num_classes, device)
            results[name]["acc"].append(acc)
            results[name]["f1"].append(f1)
            print(f"  {name:<24} acc={acc:.4f}  f1={f1:.4f}")

    print("\n=== 5-FOLD CROSS-VALIDATION SUMMARY (mean ± std) ===\n")
    lines = []
    for name in model_names:
        accs = np.array(results[name]["acc"])
        f1s = np.array(results[name]["f1"])
        line = (f"{name:<24} Accuracy: {accs.mean():.4f} ± {accs.std():.4f}  "
                f"Weighted F1: {f1s.mean():.4f} ± {f1s.std():.4f}")
        print(line)
        lines.append(line)

    with open("../results/cross_validation_summary.txt", "w") as f:
        f.write("5-Fold Cross-Validation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("\n".join(lines))
        f.write("\n")


if __name__ == "__main__":
    main()