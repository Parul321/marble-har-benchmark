import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

DATA_DIR = "../data/processed"
BATCH_SIZE = 16
EPOCHS = 30
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
LR = 1e-3


class ChannelAttentionGate(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(n_features, n_features // 2 + 1),
            nn.ReLU(),
            nn.Linear(n_features // 2 + 1, n_features),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.gate(x)
        return x * weights


class TranHAR(nn.Module):
    def __init__(self, n_features, num_classes, d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS):
        super().__init__()
        self.channel_attention = ChannelAttentionGate(n_features)
        self.input_embedding = nn.Linear(1, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, n_features, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=64,
            dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.channel_attention(x)
        x = x.unsqueeze(-1)
        x = self.input_embedding(x)
        x = x + self.positional_encoding
        x = self.transformer_encoder(x)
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
    model = TranHAR(n_features, num_classes).to(device)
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
    print(f"\nTRANHAR RESULTS -> Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")

    with open("../results/tranhar_results.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nWeighted F1: {f1:.4f}\n")


if __name__ == "__main__":
    main()