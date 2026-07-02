from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml


SEQ_LEN = 96

MAX_TRAIN_ROWS = 600_000
MAX_VALID_ROWS = 100_000
MAX_TEST_ROWS = 100_000


TIMEFRAME_GROUPS = {
    "base": "",
    "5m": "5m_",
    "15m": "15m_",
    "30m": "30m_",
    "1h": "1h_",
    "4h": "4h_",
    "1d": "1d_",
}


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(name: str):
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "ml" / f"{name}.parquet"

    df = pd.read_parquet(path)

    print(f"Loaded {name}: {len(df):,}")

    return df


def load_xgb_importance():
    path = "logs/xgboost_feature_importance.csv"

    if not Path(path).exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def select_transformer_features(df: pd.DataFrame, top_per_tf=12):
    imp = load_xgb_importance()

    selected = []

    for tf_name, prefix in TIMEFRAME_GROUPS.items():
        if prefix == "":
            tf_imp = imp[
                ~imp["feature"].str.contains(
                    r"^(5m_|15m_|30m_|1h_|4h_|1d_)",
                    regex=True,
                )
            ]
        else:
            tf_imp = imp[
                imp["feature"].str.startswith(prefix)
            ]

        top_features = tf_imp.head(top_per_tf)["feature"].tolist()

        for feat in top_features:
            if feat in df.columns:
                selected.append(feat)

    selected = list(dict.fromkeys(selected))

    print(f"Selected transformer features: {len(selected)}")

    return selected


def sample_recent(df: pd.DataFrame, max_rows: int):
    if len(df) <= max_rows:
        return df.reset_index(drop=True)

    return df.tail(max_rows).reset_index(drop=True)


def create_transformer_sequences(
    df: pd.DataFrame,
    feature_cols,
    seq_len: int,
):
    X_raw = df[feature_cols].astype(np.float32).to_numpy()
    y_raw = df["target"].astype(np.int64).to_numpy()

    n = len(df) - seq_len

    X = np.zeros(
        (
            n,
            seq_len,
            len(feature_cols),
        ),
        dtype=np.float32,
    )

    y = np.zeros(n, dtype=np.int64)

    for i in range(n):
        X[i] = X_raw[i:i + seq_len]
        y[i] = y_raw[i + seq_len]

    return X, y


def save_arrays(name, X, y):
    config = load_config()

    out_dir = Path(config["paths"]["processed_data"]) / "transformer"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / f"X_{name}.npy", X)
    np.save(out_dir / f"y_{name}.npy", y)

    print(f"Saved {name}: X={X.shape}, y={y.shape}")


def main():
    train = sample_recent(load_split("train"), MAX_TRAIN_ROWS)
    valid = sample_recent(load_split("valid"), MAX_VALID_ROWS)
    test = sample_recent(load_split("test"), MAX_TEST_ROWS)

    feature_cols = select_transformer_features(train, top_per_tf=12)

    for name, df in [
        ("train", train),
        ("valid", valid),
        ("test", test),
    ]:
        print(f"\nCreating transformer sequences: {name}")

        X, y = create_transformer_sequences(
            df=df,
            feature_cols=feature_cols,
            seq_len=SEQ_LEN,
        )

        save_arrays(name, X, y)

    config = load_config()

    out_dir = Path(config["paths"]["processed_data"]) / "transformer"

    with open(out_dir / "transformer_features.json", "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=4)

    print("\nTransformer sequence preparation complete.")


if __name__ == "__main__":
    main()