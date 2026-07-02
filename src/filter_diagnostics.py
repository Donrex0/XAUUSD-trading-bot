from pathlib import Path
from itertools import combinations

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


def evaluate_signal(df: pd.DataFrame, signal_col: str, direction: int) -> dict:
    subset = df[df[signal_col] == 1].copy()

    if len(subset) == 0:
        return {
            "signal": signal_col,
            "direction": direction,
            "count": 0,
            "accuracy": np.nan,
            "buy_count": 0,
            "sell_count": 0,
            "hold_count": 0,
        }

    return {
        "signal": signal_col,
        "direction": direction,
        "count": len(subset),
        "accuracy": (subset["label"] == direction).mean(),
        "buy_count": int((subset["label"] == 1).sum()),
        "sell_count": int((subset["label"] == -1).sum()),
        "hold_count": int((subset["label"] == 0).sum()),
    }


def single_filter_report(df: pd.DataFrame) -> pd.DataFrame:
    filters = [c for c in df.columns if c.startswith("filter_")]

    rows = []

    for col in filters:
        subset = df[df[col] == 1]

        if len(subset) == 0:
            continue

        rows.append(
            {
                "filter": col,
                "count": len(subset),
                "pct_data": len(subset) / len(df) * 100,
                "buy_precision": (subset["label"] == 1).mean(),
                "sell_precision": (subset["label"] == -1).mean(),
                "hold_rate": (subset["label"] == 0).mean(),
            }
        )

    result = pd.DataFrame(rows)
    result = result.sort_values("buy_precision", ascending=False)

    return result


def evaluate_filter_combo(
    df: pd.DataFrame,
    filters: list[str],
    direction: int,
) -> dict:
    mask = np.ones(len(df), dtype=bool)

    for col in filters:
        mask &= df[col].to_numpy() == 1

    subset = df.loc[mask]

    if len(subset) == 0:
        return {
            "filters": " + ".join(filters),
            "direction": direction,
            "count": 0,
            "accuracy": np.nan,
            "hold_rate": np.nan,
        }

    return {
        "filters": " + ".join(filters),
        "direction": direction,
        "count": len(subset),
        "accuracy": (subset["label"] == direction).mean(),
        "hold_rate": (subset["label"] == 0).mean(),
    }


def combo_report(df: pd.DataFrame, direction: int, max_combo_size: int = 4) -> pd.DataFrame:
    if direction == 1:
        candidate_filters = [
            "filter_session",
            "filter_base_regime_ok",
            "filter_htf_regime_ok",
            "filter_volume_ok",
            "filter_bullish_candle",
            "filter_bullish_momentum",
            "filter_bullish_mtf",
            "filter_bullish_location",
        ]
    else:
        candidate_filters = [
            "filter_session",
            "filter_base_regime_ok",
            "filter_htf_regime_ok",
            "filter_volume_ok",
            "filter_bearish_candle",
            "filter_bearish_momentum",
            "filter_bearish_mtf",
            "filter_bearish_location",
        ]

    rows = []

    for size in range(1, max_combo_size + 1):
        for combo in combinations(candidate_filters, size):
            rows.append(evaluate_filter_combo(df, list(combo), direction))

    result = pd.DataFrame(rows)
    result = result[result["count"] >= 100]
    result = result.sort_values(["accuracy", "count"], ascending=[False, False])

    return result


def relaxed_signal_tests(df: pd.DataFrame) -> pd.DataFrame:
    tests = {}

    tests["buy_session_mtf_momentum"] = (
        (df["filter_session"] == 1)
        & (df["filter_bullish_mtf"] == 1)
        & (df["filter_bullish_momentum"] == 1)
    )

    tests["sell_session_mtf_momentum"] = (
        (df["filter_session"] == 1)
        & (df["filter_bearish_mtf"] == 1)
        & (df["filter_bearish_momentum"] == 1)
    )

    tests["buy_session_mtf_location"] = (
        (df["filter_session"] == 1)
        & (df["filter_bullish_mtf"] == 1)
        & (df["filter_bullish_location"] == 1)
    )

    tests["sell_session_mtf_location"] = (
        (df["filter_session"] == 1)
        & (df["filter_bearish_mtf"] == 1)
        & (df["filter_bearish_location"] == 1)
    )

    tests["buy_session_candle_momentum"] = (
        (df["filter_session"] == 1)
        & (df["filter_bullish_candle"] == 1)
        & (df["filter_bullish_momentum"] == 1)
    )

    tests["sell_session_candle_momentum"] = (
        (df["filter_session"] == 1)
        & (df["filter_bearish_candle"] == 1)
        & (df["filter_bearish_momentum"] == 1)
    )

    rows = []

    for name, mask in tests.items():
        direction = 1 if name.startswith("buy") else -1
        subset = df.loc[mask]

        rows.append(
            {
                "test": name,
                "direction": direction,
                "count": len(subset),
                "accuracy": (subset["label"] == direction).mean() if len(subset) else np.nan,
                "buy_labels": int((subset["label"] == 1).sum()),
                "sell_labels": int((subset["label"] == -1).sum()),
                "hold_labels": int((subset["label"] == 0).sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("accuracy", ascending=False)


def save_report(df: pd.DataFrame, name: str, config_path: str = "config/config.yaml") -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["logs"]) / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / name
    df.to_csv(output_path, index=False)

    print(f"Saved report: {output_path}")


def main() -> None:
    df = load_entry_dataset()

    print("\nExisting strict rule signals:")
    print(evaluate_signal(df, "buy_rule_signal", 1))
    print(evaluate_signal(df, "sell_rule_signal", -1))

    print("\nSingle filter report...")
    single = single_filter_report(df)
    print(single.head(20))
    save_report(single, "single_filter_report.csv")

    print("\nBest BUY filter combinations...")
    buy_combos = combo_report(df, direction=1, max_combo_size=4)
    print(buy_combos.head(25))
    save_report(buy_combos, "buy_combo_report.csv")

    print("\nBest SELL filter combinations...")
    sell_combos = combo_report(df, direction=-1, max_combo_size=4)
    print(sell_combos.head(25))
    save_report(sell_combos, "sell_combo_report.csv")

    print("\nRelaxed signal tests...")
    relaxed = relaxed_signal_tests(df)
    print(relaxed)
    save_report(relaxed, "relaxed_signal_tests.csv")


if __name__ == "__main__":
    main()