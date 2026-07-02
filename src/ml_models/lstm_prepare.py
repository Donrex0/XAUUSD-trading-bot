from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml


SEQ_LEN = 80
MAX_TRAIN_ROWS = 800_000
MAX_VALID_ROWS = 120_000
MAX_TEST_ROWS = 120_000


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_columns():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "ml" / "feature_columns.txt"
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f.readlines()]


def load_split(name: str):
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "ml" / f"{name}.parquet"
    df = pd.read_parquet(path)
    print(f"Loaded {name}: {len(df):,}")
    return df


def select_top_features(feature_cols, importance_path="logs/xgboost_feature_importance.csv", top_n=60):
    imp = pd.read_csv(importance_path)
    top = imp.head(top_n)["feature"].tolist()
    selected = [c for c in top if c in feature_cols]
    print(f"Selected LSTM features: {len(selected)}")
    return selected


def sample_recent(df: pd.DataFrame, max_rows: int):
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.tail(max_rows).reset_index(drop=True)


def create_sequences(df: pd.DataFrame, feature_cols, seq_len: int):
    X_raw = df[feature_cols].astype(np.float32).to_numpy()
    y_raw = df["target"].astype(np.int64).to_numpy()

    n = len(df) - seq_len

    X = np.zeros((n, seq_len, len(feature_cols)), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)

    for i in range(n):
        X[i] = X_raw[i : i + seq_len]
        y[i] = y_raw[i + seq_len]

    return X, y


def save_arrays(name, X, y):
    config = load_config()
    out_dir = Path(config["paths"]["processed_data"]) / "sequences"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / f"X_{name}.npy", X)
    np.save(out_dir / f"y_{name}.npy", y)

    print(f"Saved {name}: X={X.shape}, y={y.shape}")


def main():
    feature_cols = load_feature_columns()
    selected_features = select_top_features(feature_cols, top_n=60)

    train = sample_recent(load_split("train"), MAX_TRAIN_ROWS)
    valid = sample_recent(load_split("valid"), MAX_VALID_ROWS)
    test = sample_recent(load_split("test"), MAX_TEST_ROWS)

    for name, df in [("train", train), ("valid", valid), ("test", test)]:
        print(f"\nCreating {name} sequences...")
        X, y = create_sequences(df, selected_features, SEQ_LEN)
        save_arrays(name, X, y)

    config = load_config()
    out_dir = Path(config["paths"]["processed_data"]) / "sequences"

    with open(out_dir / "lstm_features.json", "w", encoding="utf-8") as f:
        json.dump(selected_features, f, indent=4)

    print("\nLSTM sequence preparation complete.")


if __name__ == "__main__":
    main()