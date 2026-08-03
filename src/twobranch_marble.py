import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

DATA_DIR = "../data/processed"
BATCH_SIZE = 16
EPOCHS = 30
D_MODEL = 32
LR = 1e-3
LAMBDA_ALIGN = 0.1


class DomainInvariantBranch(nn.Module):
    """Learns features meant to generalize across subjects/sessions."""
    def __init__(self, n_features, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Linear(64, d_model),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class DomainSpecificBranch(nn.Module):
    """Learns sharper, more idiosyncratic patterns specific to this data."""
    def __init__(self, n_features, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, d_model),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    """Learns how much to trust each branch per sample, instead of a
    fixed concatenation - the gate itself is input-dependent."""
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, invariant, specific):
        combined = torch.cat([invariant, specific], dim=-1)
        alpha = self.gate(combined)
        return alpha * invariant + (1 - alpha) * specific


class TwoBranchHAR(nn.Module):
    def __init__(self, n_features, num_classes, d_model=D_MODEL):
        super().__init__()
        self.invariant_branch = DomainInvariantBranch(n_features, d_model)
        self.specific_branch = DomainSpecificBranch(n_features, d_model)
        self.fusion = GatedFusion(d_model)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        z_inv = self.invariant_branch(x)
        z_spec = self.specific_branch(x)
        fused = self.fusion(z_inv, z_spec)
        logits = self.classifier(fused)
        return logits, z_inv, z_spec


def load_data():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    return X_train, X_test, y_train, y_test


def within_class_variance_penalty(z_inv, labels):
    """Encourages the invariant branch to give similar embeddings to
    same-class samples - a lightweight proxy for domain-invariance when
    you don't have explicit domain/subject labels to align against."""
    penalty = 0.0
    unique_labels = labels.unique()
    for lbl in unique_labels:
        mask = labels == lbl
        if mask.sum() > 1:
            class_feats = z_inv[mask]
            penalty += class_feats.var(dim=0, unbiased=False).mean()
    return penalty / max(len(unique_labels), 1)


def main():
    X_train, X_test, y_train, y_test = load_data()
    num_classes = int(max(y_train.max(), y_test.max()) + 1)
    n_features = X_train.shape[1]

    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                             torch.tensor(y_test, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoBranchHAR(n_features, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    print(f"Training on device: {device}")
    print(f"Classes: {num_classes}, Feature dim: {n_features}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, z_inv, z_spec = model(xb)
            cls_loss = criterion(logits, yb)
            align_loss = within_class_variance_penalty(z_inv, yb)
            loss = cls_loss + LAMBDA_ALIGN * align_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{EPOCHS} - loss: {avg_loss:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits, _, _ = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    print(f"\nTWO-BRANCH RESULTS -> Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")

    with open("../results/twobranch_results.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nWeighted F1: {f1:.4f}\n")


if __name__ == "__main__":
    main()