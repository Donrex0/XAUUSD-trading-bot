from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_entry_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    path = Path(config["paths"]["processed_data"]) / "entry" / "xauusd_1m_entry.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Missing entry dataset: {path}")

    df = pd.read_parquet(path)
    print(f"Loaded entry dataset: {len(df):,} rows")
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # XGBoost multiclass needs labels 0, 1, 2
    # Original:
    # -1 = SELL
    #  0 = HOLD
    #  1 = BUY
    #
    # Encoded:
    # 0 = SELL
    # 1 = HOLD
    # 2 = BUY
    out["target"] = out["label"].map({-1: 0, 0: 1, 1: 2}).astype(int)

    return out


def remove_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    leakage_keywords = [
        "label",
        "target",
        "hit_bars",
        "label_lookahead",
        "label_rr",
        "label_atr_multiplier",
        "regime_name",
        "timeframe",
    ]

    columns_to_drop = []

    for col in out.columns:
        for key in leakage_keywords:
            if key in col:
                columns_to_drop.append(col)
                break

    columns_to_drop = list(set(columns_to_drop))

    preserved = ["datetime", "target", "label"]
    columns_to_drop = [c for c in columns_to_drop if c not in preserved]

    out = out.drop(columns=columns_to_drop, errors="ignore")

    return out


def clean_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    numeric_cols = [c for c in out.columns if c != "datetime"]

    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].replace(np.inf, np.nan)
        out[col] = out[col].replace(-np.inf, np.nan)
        out[col] = out[col].fillna(0)

        if col not in ["target", "label"]:
            out[col] = out[col].astype(np.float32)

    return out


def split_by_date(df: pd.DataFrame):
    """
    Walk-forward style split.

    Dataset range is 2004-2026.
    We use a long train period, validation near recent history,
    and final test fully untouched.
    """

    train_end = pd.Timestamp("2023-12-31 23:59:59")
    valid_end = pd.Timestamp("2024-12-31 23:59:59")

    train = df[df["datetime"] <= train_end].copy()
    valid = df[(df["datetime"] > train_end) & (df["datetime"] <= valid_end)].copy()
    test = df[df["datetime"] > valid_end].copy()

    print("\nDate splits:")
    print(f"Train: {train['datetime'].min()} → {train['datetime'].max()} | rows={len(train):,}")
    print(f"Valid: {valid['datetime'].min()} → {valid['datetime'].max()} | rows={len(valid):,}")
    print(f"Test : {test['datetime'].min()} → {test['datetime'].max()} | rows={len(test):,}")

    return train, valid, test


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = {
        "datetime",
        "label",
        "target",
    }

    feature_cols = [c for c in df.columns if c not in exclude]

    return feature_cols


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in out.columns:
        if col == "datetime":
            continue

        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype(np.float32)

        elif pd.api.types.is_integer_dtype(out[col]):
            if out[col].min() >= -128 and out[col].max() <= 127:
                out[col] = out[col].astype(np.int8)
            elif out[col].min() >= -32768 and out[col].max() <= 32767:
                out[col] = out[col].astype(np.int16)
            else:
                out[col] = out[col].astype(np.int32)

    return out


def save_ml_splits(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: List[str],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)

    output_dir = Path(config["paths"]["processed_data"]) / "ml"
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(output_dir / "train.parquet", index=False)
    valid.to_parquet(output_dir / "valid.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)

    feature_path = output_dir / "feature_columns.txt"
    with open(feature_path, "w", encoding="utf-8") as f:
        for col in feature_cols:
            f.write(col + "\n")

    print(f"\nSaved train: {output_dir / 'train.parquet'}")
    print(f"Saved valid: {output_dir / 'valid.parquet'}")
    print(f"Saved test : {output_dir / 'test.parquet'}")
    print(f"Saved features: {feature_path}")
    print(f"Feature count: {len(feature_cols)}")


def print_target_distribution(name: str, df: pd.DataFrame) -> None:
    print(f"\n{name} target distribution:")
    print(df["target"].value_counts(normalize=False).sort_index())
    print(df["target"].value_counts(normalize=True).sort_index())


def main() -> None:
    df = load_entry_dataset()

    df = encode_target(df)
    df = remove_leakage_columns(df)
    df = clean_numeric_features(df)
    # df = reduce_memory(df)

    train, valid, test = split_by_date(df)

    feature_cols = get_feature_columns(df)

    print_target_distribution("Train", train)
    print_target_distribution("Valid", valid)
    print_target_distribution("Test", test)

    save_ml_splits(train, valid, test, feature_cols)


if __name__ == "__main__":
    main()