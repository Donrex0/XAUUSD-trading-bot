from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix


CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_columns(config_path: str = "config/config.yaml") -> list[str]:
    config = load_config(config_path)
    path = Path(config["paths"]["processed_data"]) / "ml" / "feature_columns.txt"

    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines()]


def load_model_and_data(config_path: str = "config/config.yaml"):
    config = load_config(config_path)

    model_path = Path(config["paths"]["models"]) / "xgboost_model.pkl"
    test_path = Path(config["paths"]["processed_data"]) / "ml" / "test.parquet"
    valid_path = Path(config["paths"]["processed_data"]) / "ml" / "valid.parquet"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    model = joblib.load(model_path)
    feature_cols = load_feature_columns(config_path)

    valid = pd.read_parquet(valid_path)
    test = pd.read_parquet(test_path)

    return model, valid, test, feature_cols


def build_xy(df: pd.DataFrame, feature_cols: list[str]):
    X = df[feature_cols].astype(np.float32)
    y = df["target"].astype(np.int32).to_numpy()
    return X, y


def threshold_report(probs: np.ndarray, y_true: np.ndarray, thresholds: list[float]) -> pd.DataFrame:
    rows = []

    for threshold in thresholds:
        buy_mask = probs[:, CLASS_BUY] >= threshold
        sell_mask = probs[:, CLASS_SELL] >= threshold

        conflict_mask = buy_mask & sell_mask
        buy_mask = buy_mask & ~conflict_mask
        sell_mask = sell_mask & ~conflict_mask

        trade_mask = buy_mask | sell_mask

        buy_count = int(buy_mask.sum())
        sell_count = int(sell_mask.sum())
        trade_count = int(trade_mask.sum())

        buy_precision = (
            float((y_true[buy_mask] == CLASS_BUY).mean())
            if buy_count > 0
            else np.nan
        )

        sell_precision = (
            float((y_true[sell_mask] == CLASS_SELL).mean())
            if sell_count > 0
            else np.nan
        )

        overall_precision = (
            float(
                (
                    ((y_true[buy_mask] == CLASS_BUY).sum())
                    + ((y_true[sell_mask] == CLASS_SELL).sum())
                )
                / trade_count
            )
            if trade_count > 0
            else np.nan
        )

        hold_rate_among_trades = (
            float((y_true[trade_mask] == CLASS_HOLD).mean())
            if trade_count > 0
            else np.nan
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
                "hold_rate_among_trades": hold_rate_among_trades,
            }
        )

    return pd.DataFrame(rows)


def direction_specific_report(
    probs: np.ndarray,
    y_true: np.ndarray,
    direction_class: int,
    thresholds: list[float],
) -> pd.DataFrame:
    rows = []

    for threshold in thresholds:
        mask = probs[:, direction_class] >= threshold
        count = int(mask.sum())

        if count == 0:
            precision = np.nan
            hold_rate = np.nan
            opposite_rate = np.nan
        else:
            precision = float((y_true[mask] == direction_class).mean())
            hold_rate = float((y_true[mask] == CLASS_HOLD).mean())

            if direction_class == CLASS_BUY:
                opposite_rate = float((y_true[mask] == CLASS_SELL).mean())
            else:
                opposite_rate = float((y_true[mask] == CLASS_BUY).mean())

        rows.append(
            {
                "direction": "BUY" if direction_class == CLASS_BUY else "SELL",
                "threshold": threshold,
                "count": count,
                "precision": precision,
                "hold_rate": hold_rate,
                "opposite_rate": opposite_rate,
            }
        )

    return pd.DataFrame(rows)


def save_reports(
    valid_report: pd.DataFrame,
    test_report: pd.DataFrame,
    valid_buy: pd.DataFrame,
    valid_sell: pd.DataFrame,
    test_buy: pd.DataFrame,
    test_sell: pd.DataFrame,
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["logs"]) / "thresholds"
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_report.to_csv(output_dir / "valid_threshold_report.csv", index=False)
    test_report.to_csv(output_dir / "test_threshold_report.csv", index=False)

    valid_buy.to_csv(output_dir / "valid_buy_threshold_report.csv", index=False)
    valid_sell.to_csv(output_dir / "valid_sell_threshold_report.csv", index=False)

    test_buy.to_csv(output_dir / "test_buy_threshold_report.csv", index=False)
    test_sell.to_csv(output_dir / "test_sell_threshold_report.csv", index=False)

    print(f"\nSaved threshold reports to: {output_dir}")


def main():
    model, valid_df, test_df, feature_cols = load_model_and_data()

    thresholds = [
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
    ]

    print("Building valid matrix...")
    X_valid, y_valid = build_xy(valid_df, feature_cols)

    print("Predicting valid probabilities...")
    valid_probs = model.predict_proba(X_valid)

    print("Building test matrix...")
    X_test, y_test = build_xy(test_df, feature_cols)

    print("Predicting test probabilities...")
    test_probs = model.predict_proba(X_test)

    valid_report = threshold_report(valid_probs, y_valid, thresholds)
    test_report = threshold_report(test_probs, y_test, thresholds)

    valid_buy = direction_specific_report(valid_probs, y_valid, CLASS_BUY, thresholds)
    valid_sell = direction_specific_report(valid_probs, y_valid, CLASS_SELL, thresholds)

    test_buy = direction_specific_report(test_probs, y_test, CLASS_BUY, thresholds)
    test_sell = direction_specific_report(test_probs, y_test, CLASS_SELL, thresholds)

    print("\nVALID combined threshold report:")
    print(valid_report)

    print("\nTEST combined threshold report:")
    print(test_report)

    print("\nTEST BUY threshold report:")
    print(test_buy)

    print("\nTEST SELL threshold report:")
    print(test_sell)

    save_reports(
        valid_report,
        test_report,
        valid_buy,
        valid_sell,
        test_buy,
        test_sell,
    )


if __name__ == "__main__":
    main()