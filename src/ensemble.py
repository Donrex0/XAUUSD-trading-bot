from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml


CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2

XGB_THRESHOLD = 0.70
LSTM_THRESHOLD = 0.65

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4096
SEQ_LEN = 80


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


def load_feature_columns():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "ml" / "feature_columns.txt"

    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f.readlines()]


def load_lstm_features():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "sequences" / "lstm_features.json"

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_models(input_size):
    config = load_config()

    xgb_path = Path(config["paths"]["models"]) / "xgboost_model.pkl"
    lstm_path = Path(config["paths"]["models"]) / "lstm_model.pt"

    xgb_model = joblib.load(xgb_path)

    lstm_model = LSTMModel(input_size=input_size).to(DEVICE)
    lstm_model.load_state_dict(torch.load(lstm_path, map_location=DEVICE))
    lstm_model.eval()

    return xgb_model, lstm_model


def load_signal_dataset():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "signals" / "xauusd_1m_signals.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Missing signal dataset: {path}")

    df = pd.read_parquet(path)
    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"Loaded signal dataset: {len(df):,}")
    return df


def add_lstm_predictions(df, lstm_model, lstm_features):
    out = df

    n = len(out)

    lstm_sell = np.zeros(n, dtype=np.float32)
    lstm_hold = np.zeros(n, dtype=np.float32)
    lstm_buy = np.zeros(n, dtype=np.float32)

    X_raw = out[lstm_features].astype(np.float32).to_numpy()

    valid_indices = list(range(SEQ_LEN, n))

    print(f"LSTM ensemble predictions: {len(valid_indices):,} rows")

    with torch.no_grad():
        for start in range(0, len(valid_indices), BATCH_SIZE):
            batch_indices = valid_indices[start:start + BATCH_SIZE]

            X_batch = np.zeros(
                (len(batch_indices), SEQ_LEN, len(lstm_features)),
                dtype=np.float32,
            )

            for j, idx in enumerate(batch_indices):
                X_batch[j] = X_raw[idx - SEQ_LEN:idx]

            X_tensor = torch.tensor(X_batch, dtype=torch.float32).to(DEVICE)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = lstm_model(X_tensor)

            probs = torch.softmax(logits, dim=1).cpu().numpy()

            for j, idx in enumerate(batch_indices):
                lstm_sell[idx] = probs[j, CLASS_SELL]
                lstm_hold[idx] = probs[j, CLASS_HOLD]
                lstm_buy[idx] = probs[j, CLASS_BUY]

            if start % (BATCH_SIZE * 10) == 0:
                print(f"Predicted {start:,} / {len(valid_indices):,}")

    out["lstm_sell_prob"] = lstm_sell
    out["lstm_hold_prob"] = lstm_hold
    out["lstm_buy_prob"] = lstm_buy

    out["lstm_confidence"] = out[
        ["lstm_sell_prob", "lstm_hold_prob", "lstm_buy_prob"]
    ].max(axis=1)

    out["lstm_direction"] = 0
    out.loc[
        (out["lstm_buy_prob"] >= LSTM_THRESHOLD)
        & (out["lstm_buy_prob"] > out["lstm_sell_prob"])
        & (out["lstm_buy_prob"] > out["lstm_hold_prob"]),
        "lstm_direction",
    ] = 1

    out.loc[
        (out["lstm_sell_prob"] >= LSTM_THRESHOLD)
        & (out["lstm_sell_prob"] > out["lstm_buy_prob"])
        & (out["lstm_sell_prob"] > out["lstm_hold_prob"]),
        "lstm_direction",
    ] = -1

    return out


def add_ensemble_signal(df):
    out = df

    out["xgb_vote"] = 0

    out.loc[
        (out["xgb_buy_prob"] >= XGB_THRESHOLD)
        & (out["xgb_buy_prob"] > out["xgb_sell_prob"])
        & (out["xgb_buy_prob"] > out["xgb_hold_prob"]),
        "xgb_vote",
    ] = 1

    out.loc[
        (out["xgb_sell_prob"] >= XGB_THRESHOLD)
        & (out["xgb_sell_prob"] > out["xgb_buy_prob"])
        & (out["xgb_sell_prob"] > out["xgb_hold_prob"]),
        "xgb_vote",
    ] = -1

    out["ensemble_signal"] = 0

    out.loc[
        (out["xgb_vote"] == 1)
        & (out["lstm_direction"] == 1)
        & (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1),
        "ensemble_signal",
    ] = 1

    out.loc[
        (out["xgb_vote"] == -1)
        & (out["lstm_direction"] == -1)
        & (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1),
        "ensemble_signal",
    ] = -1

    out["ensemble_confidence"] = 0.0

    buy_mask = out["ensemble_signal"] == 1
    sell_mask = out["ensemble_signal"] == -1

    out.loc[buy_mask, "ensemble_confidence"] = (
        out.loc[buy_mask, "xgb_buy_prob"] * 0.6
        + out.loc[buy_mask, "lstm_buy_prob"] * 0.4
    )

    out.loc[sell_mask, "ensemble_confidence"] = (
        out.loc[sell_mask, "xgb_sell_prob"] * 0.6
        + out.loc[sell_mask, "lstm_sell_prob"] * 0.4
    )

    return out


def print_ensemble_report(df):
    print("\nENSEMBLE SIGNAL COUNTS")
    print("=" * 60)
    print(df["ensemble_signal"].value_counts().sort_index())

    sig = df[df["ensemble_signal"] != 0]

    if len(sig) == 0:
        print("No ensemble signals.")
        return

    print(f"\nTotal ensemble signals: {len(sig):,}")

    if "label" in sig.columns:
        precision = (sig["ensemble_signal"] == sig["label"]).mean()
        print(f"Ensemble directional precision: {precision:.4f}")

        print("\nBreakdown:")
        print(sig.groupby("ensemble_signal")["label"].value_counts())


def save_ensemble_dataset(df):
    config = load_config()
    out_dir = Path(config["paths"]["processed_data"]) / "ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "xauusd_1m_ensemble.parquet"
    df.to_parquet(path, index=False)

    print(f"\nSaved ensemble dataset: {path}")


def main():
    print(f"Using device: {DEVICE}")

    df = load_signal_dataset()

    xgb_features = load_feature_columns()
    lstm_features = load_lstm_features()

    _, lstm_model = load_models(input_size=len(lstm_features))

    df = add_lstm_predictions(df, lstm_model, lstm_features)
    df = add_ensemble_signal(df)

    print_ensemble_report(df)
    save_ensemble_dataset(df)


if __name__ == "__main__":
    main()