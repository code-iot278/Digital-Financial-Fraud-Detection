# =========================================================
# OCTAVE-ENHANCED TEMPORAL CONVOLUTIONAL NETWORK (Oct-TCN)
# CSV INPUT + TRAINING + ACCURACY
# =========================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =========================================================
# 1. CAUSAL DILATED CONVOLUTION
# =========================================================
class CausalDilatedConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.padding
        )

    def forward(self, x):
        x = self.conv(x)
        return x[:, :, :-self.padding]


# =========================================================
# 2. OCTAVE CONVOLUTION (1D)
# =========================================================
class OctaveConv1D(nn.Module):
    def __init__(self, channels, alpha=0.5):
        super().__init__()
        self.high_ch = int((1 - alpha) * channels)
        self.low_ch = channels - self.high_ch

        self.conv_h = nn.Conv1d(self.high_ch, self.high_ch, 3, padding=1)
        self.conv_l = nn.Conv1d(self.low_ch, self.low_ch, 3, padding=1)

        self.avg_pool = nn.AvgPool1d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        H, L = torch.split(x, [self.high_ch, self.low_ch], dim=1)

        H = self.conv_h(H)
        L = self.avg_pool(L)
        L = self.conv_l(L)

        L_up = self.upsample(L)
        L_up = L_up[:, :, :H.size(-1)]

        return torch.cat([H, L_up], dim=1)


# =========================================================
# 3. OCTAVE-TCN BLOCK
# =========================================================
class OctaveTCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()

        self.causal = CausalDilatedConv1D(
            in_ch, out_ch, kernel_size, dilation
        )
        self.octave = OctaveConv1D(out_ch)

        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        res = self.residual(x)
        x = self.causal(x)
        x = self.octave(x)
        return self.relu(x + res)


# =========================================================
# 4. OCTAVE-TCN MODEL
# =========================================================
class OctaveTCN(nn.Module):
    def __init__(self, input_channels, num_classes,
                 L=5, kernel_size=3, hidden_channels=64):
        super().__init__()

        layers = []
        dilation = 1
        in_ch = input_channels

        for _ in range(L):
            layers.append(
                OctaveTCNBlock(
                    in_ch, hidden_channels,
                    kernel_size, dilation
                )
            )
            in_ch = hidden_channels
            dilation *= 2

        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, x):
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# =========================================================
# 5. CSV DATASET LOADER
# =========================================================
class CSVDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)

        self.X = df.iloc[:, :-1].values.astype(np.float32)
        self.y = df.iloc[:, -1].values.astype(np.int64)

        self.X = torch.tensor(self.X).unsqueeze(1)  # (N, 1, T)
        self.y = torch.tensor(self.y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =========================================================
# 6. TRAIN & EVALUATION
# =========================================================
def train_and_evaluate(csv_file, num_classes, epochs=30, batch_size=32):

    dataset = CSVDataset(csv_file)

    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=dataset.y,
        random_state=42
    )

    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_idx),
        batch_size=batch_size, shuffle=True
    )

    test_loader = DataLoader(
        torch.utils.data.Subset(dataset, test_idx),
        batch_size=batch_size, shuffle=False
    )

    model = OctaveTCN(
        input_channels=1,
        num_classes=num_classes,
        L=6
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # ------------------ TRAIN ------------------
    for epoch in range(epochs):
        model.train()
        loss_sum = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {loss_sum:.4f}")

    # ------------------ TEST ------------------
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in test_loader:
            out = model(x)
            pred = torch.argmax(out, dim=1)
            y_true.extend(y.numpy())
            y_pred.extend(pred.numpy())

    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")

    return acc


# =========================================================
# 7. RUN
# =========================================================
if __name__ == "__main__":
    csv_path = "input_data.csv"   # <-- YOUR CSV FILE
    num_classes = 5               # <-- CHANGE IF NEEDED

    train_and_evaluate(csv_path, num_classes)
