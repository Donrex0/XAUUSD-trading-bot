from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml


CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4096


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden1=256, hidden2=128, hidden3=64, dropout=0.35, num_classes=3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.lstm3 = nn.LSTM(input_size=hidden2, hidden_size=hidden3, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden3, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def load_data(split: str):
    config = load_config()
    seq_dir = Path(config["paths"]["processed_data"]) / "sequences"
    X = np.load(seq_dir / f"X_{split}.npy", mmap_mode="r")
    y = np.load(seq_dir / f"y_{split}.npy", mmap_mode="r")
    return X, y


def load_model(input_size):
    config = load_config()
    model_path = Path(config["paths"]["models"]) / "lstm_model.pt"

    model = LSTMModel(input_size=input_size).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model


def predict_probs(model, X):
    probs_all = []

    with torch.no_grad():
        for start in range(0, len(X), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(X))
            batch = torch.tensor(np.array(X[start:end], copy=True), dtype=torch.float32).to(DEVICE)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(batch)

            probs = torch.softmax(logits, dim=1)
            probs_all.append(probs.cpu().numpy())

    return np.vstack(probs_all)


def threshold_report(probs, y, thresholds):
    rows = []

    for threshold in thresholds:
        buy_mask = probs[:, CLASS_BUY] >= threshold
        sell_mask = probs[:, CLASS_SELL] >= threshold

        trade_mask = buy_mask | sell_mask
        trade_count = int(trade_mask.sum())

        buy_count = int(buy_mask.sum())
        sell_count = int(sell_mask.sum())

        buy_precision = float((y[buy_mask] == CLASS_BUY).mean()) if buy_count else np.nan
        sell_precision = float((y[sell_mask] == CLASS_SELL).mean()) if sell_count else np.nan

        overall_precision = (
            float(
                ((y[buy_mask] == CLASS_BUY).sum() + (y[sell_mask] == CLASS_SELL).sum())
                / trade_count
            )
            if trade_count else np.nan
        )

        rows.append(
            {
                "threshold": threshold,
                "trade_count": trade_count,
                "buy_count": buy_count,
                "sell_count": sell_count,
                "buy_precision": buy_precision,
                "sell_precision": sell_precision,
                "overall_precision": overall_precision,
            }
        )

    return pd.DataFrame(rows)


def main():
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    X_test, y_test = load_data("test")
    model = load_model(input_size=X_test.shape[2])

    print(f"Using device: {DEVICE}")
    print("Predicting LSTM test probabilities...")

    probs = predict_probs(model, X_test)
    report = threshold_report(probs, np.array(y_test), thresholds)

    print("\nLSTM TEST THRESHOLD REPORT")
    print(report)

    config = load_config()
    out_dir = Path(config["paths"]["logs"]) / "thresholds"
    out_dir.mkdir(parents=True, exist_ok=True)

    report.to_csv(out_dir / "lstm_test_threshold_report.csv", index=False)
    print(f"\nSaved: {out_dir / 'lstm_test_threshold_report.csv'}")


if __name__ == "__main__":
    main()