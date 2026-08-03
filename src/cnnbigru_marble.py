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
GRU_HIDDEN = 32
LR = 1e-3


class MultiBranchCNN(nn.Module):
    """Three parallel 1D conv branches with different kernel sizes,
    so the model reads local relationships between neighboring
    engineered features at multiple scales at once."""
    def __init__(self, in_channels=1, out_channels=16):
        super().__init__()
        self.branch3 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.branch5 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.branch7 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3)
        self.bn = nn.BatchNorm1d(out_channels * 3)
        self.act = nn.ReLU()

    def forward(self, x):
        # x: (batch, 1, n_features)
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        out = torch.cat([b3, b5, b7], dim=1)  # (batch, out_channels*3, n_features)
        out = self.act(self.bn(out))
        return out


class CNNBiGRUTransformer(nn.Module):
    def __init__(self, n_features, num_classes, d_model=D_MODEL,
                 n_heads=N_HEADS, n_layers=N_LAYERS, gru_hidden=GRU_HIDDEN):
        super().__init__()
        cnn_out_channels = 16
        self.cnn = MultiBranchCNN(in_channels=1, out_channels=cnn_out_channels)

        cnn_feat_dim = cnn_out_channels * 3  # concatenated branches

        self.bigru = nn.GRU(
            input_size=cnn_feat_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        gru_out_dim = gru_hidden * 2  # bidirectional
        self.proj = nn.Linear(gru_out_dim, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, n_features, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=64,
            dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: (batch, n_features)
        x = x.unsqueeze(1)               # (batch, 1, n_features)
        x = self.cnn(x)                  # (batch, cnn_feat_dim, n_features)
        x = x.permute(0, 2, 1)           # (batch, n_features, cnn_feat_dim) - sequence over features

        x, _ = self.bigru(x)             # (batch, n_features, gru_hidden*2)
        x = self.proj(x)                 # (batch, n_features, d_model)
        x = x + self.positional_encoding

        x = self.transformer_encoder(x)  # global attention over feature sequence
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
    model = CNNBiGRUTransformer(n_features, num_classes).to(device)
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
    print(f"\nCNN-BiGRU-TRANSFORMER RESULTS -> Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")

    with open("../results/cnnbigru_results.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nWeighted F1: {f1:.4f}\n")


if __name__ == "__main__":
    main()