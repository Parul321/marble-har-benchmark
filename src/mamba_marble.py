import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

DATA_DIR = "../data/processed"
BATCH_SIZE = 16
EPOCHS = 30
D_MODEL = 32
D_STATE = 16
N_LAYERS = 2
LR = 1e-3


class SimpleMambaBlock(nn.Module):
    """A simplified selective state-space block, hand-built in pure PyTorch.
    Mirrors the core idea of Mamba: instead of attention (every token looking
    at every other token), each position updates a running hidden state as it
    scans through the sequence, and the update strength is *input-dependent*
    (selective) rather than fixed. This gives linear-time sequence mixing
    instead of the quadratic cost of self-attention."""

    def __init__(self, d_model, d_state=D_STATE):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input-dependent (selective) parameters — this is what makes it
        # "selective" rather than a plain fixed-decay RNN
        self.delta_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)

        # Learnable state-space matrix (diagonal, negative for stability)
        self.A_log = nn.Parameter(torch.log(torch.rand(d_model, d_state) * 0.5 + 0.5))

        self.D = nn.Parameter(torch.ones(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        batch, seq_len, d_model = x.shape
        residual = x
        x = self.norm(x)

        delta = F.softplus(self.delta_proj(x))          # (batch, seq, d_model)
        B = self.B_proj(x)                               # (batch, seq, d_state)
        C = self.C_proj(x)                                # (batch, seq, d_state)
        A = -torch.exp(self.A_log)                        # (d_model, d_state)

        h = torch.zeros(batch, d_model, self.d_state, device=x.device)
        outputs = []
        for t in range(seq_len):
            dA = torch.exp(delta[:, t].unsqueeze(-1) * A)         # (batch, d_model, d_state)
            dB = delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)  # (batch, d_model, d_state)
            h = h * dA + dB * x[:, t].unsqueeze(-1)
            y_t = (h * C[:, t].unsqueeze(1)).sum(dim=-1)           # (batch, d_model)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)                    # (batch, seq, d_model)
        y = y + x * self.D
        y = self.out_proj(y)
        return residual + y


class MambaHAR(nn.Module):
    def __init__(self, n_features, num_classes, d_model=D_MODEL, n_layers=N_LAYERS):
        super().__init__()
        self.input_embedding = nn.Linear(1, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, n_features, d_model))

        self.mamba_layers = nn.ModuleList([
            SimpleMambaBlock(d_model) for _ in range(n_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)                # (batch, n_features, 1)
        x = self.input_embedding(x)         # (batch, n_features, d_model)
        x = x + self.positional_encoding

        for layer in self.mamba_layers:
            x = layer(x)

        x = x.mean(dim=1)
        return self.classifier(x)


def load_data():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    return X_train, X_test, y_train, y_test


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
    model = MambaHAR(n_features, num_classes).to(device)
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
            preds = model(xb)
            loss = criterion(preds, yb)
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
            preds = model(xb).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    print(f"\nMAMBA-HAR RESULTS -> Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")

    with open("../results/mamba_results.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nWeighted F1: {f1:.4f}\n")


if __name__ == "__main__":
    main()