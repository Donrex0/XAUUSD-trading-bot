from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REGIME_TRENDING = 0
REGIME_RANGING = 1
REGIME_HIGH_VOLATILITY = 2
REGIME_CHOPPY = 3


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_mtf_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    path = Path(config["paths"]["processed_data"]) / "mtf" / "xauusd_1m_mtf.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Missing MTF dataset: {path}")

    df = pd.read_parquet(path)
    print(f"Loaded MTF dataset: {len(df):,} rows")
    return df


def add_entry_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Session filter: only London or New York strict windows from feature_engineering.py
    out["filter_session"] = (
        (out["is_london_window"] == 1) | (out["is_ny_window"] == 1)
    ).astype(int)

    # Avoid bad regimes on base 1m
    out["filter_base_regime_ok"] = (
        (out["market_regime"] != REGIME_CHOPPY)
        & (out["market_regime"] != REGIME_HIGH_VOLATILITY)
    ).astype(int)

    # Higher timeframe regime confirmation: avoid 1h/4h choppy/high-volatility
    out["filter_htf_regime_ok"] = (
        (out["1h_market_regime"] != REGIME_CHOPPY)
        & (out["1h_market_regime"] != REGIME_HIGH_VOLATILITY)
        & (out["4h_market_regime"] != REGIME_CHOPPY)
        & (out["4h_market_regime"] != REGIME_HIGH_VOLATILITY)
    ).astype(int)

    # Volume confirmation
    out["filter_volume_ok"] = (out["volume_ratio"] >= 1.2).astype(int)

    # Candle confirmation
    out["filter_bullish_candle"] = (
        (
            (out["bullish_engulfing"] == 1)
            | (out["bullish_pinbar"] == 1)
            | (
                (out["close"] > out["open"])
                & (out["body_to_range_ratio"] >= 0.6)
            )
        )
    ).astype(int)

    out["filter_bearish_candle"] = (
        (
            (out["bearish_engulfing"] == 1)
            | (out["bearish_pinbar"] == 1)
            | (
                (out["close"] < out["open"])
                & (out["body_to_range_ratio"] >= 0.6)
            )
        )
    ).astype(int)

    # Momentum confirmation
    out["filter_bullish_momentum"] = (
        (out["rsi_14"] < 72)
        & (out["rsi_14_slope_3"] > 0)
        & (out["macd_hist"] > 0)
        & (out["macd_hist_slope"] > 0)
    ).astype(int)

    out["filter_bearish_momentum"] = (
        (out["rsi_14"] > 28)
        & (out["rsi_14_slope_3"] < 0)
        & (out["macd_hist"] < 0)
        & (out["macd_hist_slope"] < 0)
    ).astype(int)

    # Multi-timeframe alignment
    out["filter_bullish_mtf"] = (
        (out["mtf_direction"] == 1)
        & (out["mtf_bullish_alignment"] >= 4)
    ).astype(int)

    out["filter_bearish_mtf"] = (
        (out["mtf_direction"] == -1)
        & (out["mtf_bearish_alignment"] >= 4)
    ).astype(int)

    # Premium/discount logic
    out["filter_bullish_location"] = (
        (
            (out["discount_zone"] == 1)
            | (out["inside_bullish_ob"] == 1)
            | (out["inside_bullish_fvg"] == 1)
            | (out["sweep_reversal_bullish"] == 1)
        )
        & (out["premium_zone"] == 0)
    ).astype(int)

    out["filter_bearish_location"] = (
        (
            (out["premium_zone"] == 1)
            | (out["inside_bearish_ob"] == 1)
            | (out["inside_bearish_fvg"] == 1)
            | (out["sweep_reversal_bearish"] == 1)
        )
        & (out["discount_zone"] == 0)
    ).astype(int)

    out["buy_rule_signal"] = (
        (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1)
        & (out["filter_volume_ok"] == 1)
        & (out["filter_bullish_candle"] == 1)
        & (out["filter_bullish_momentum"] == 1)
        & (out["filter_bullish_mtf"] == 1)
        & (out["filter_bullish_location"] == 1)
    ).astype(int)

    out["sell_rule_signal"] = (
        (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1)
        & (out["filter_volume_ok"] == 1)
        & (out["filter_bearish_candle"] == 1)
        & (out["filter_bearish_momentum"] == 1)
        & (out["filter_bearish_mtf"] == 1)
        & (out["filter_bearish_location"] == 1)
    ).astype(int)

    out["rule_signal"] = 0
    out.loc[out["buy_rule_signal"] == 1, "rule_signal"] = 1
    out.loc[out["sell_rule_signal"] == 1, "rule_signal"] = -1

    out["rule_signal_conflict"] = (
        (out["buy_rule_signal"] == 1) & (out["sell_rule_signal"] == 1)
    ).astype(int)

    out.loc[out["rule_signal_conflict"] == 1, "rule_signal"] = 0

    return out


def print_filter_report(df: pd.DataFrame) -> None:
    total = len(df)

    print("\nFilter report:")
    for col in [
        "filter_session",
        "filter_base_regime_ok",
        "filter_htf_regime_ok",
        "filter_volume_ok",
        "filter_bullish_candle",
        "filter_bearish_candle",
        "filter_bullish_momentum",
        "filter_bearish_momentum",
        "filter_bullish_mtf",
        "filter_bearish_mtf",
        "filter_bullish_location",
        "filter_bearish_location",
        "buy_rule_signal",
        "sell_rule_signal",
    ]:
        if col in df.columns:
            count = int(df[col].sum())
            pct = count / total * 100
            print(f"{col:30s}: {count:12,} | {pct:6.3f}%")

    print("\nRule signal counts:")
    print(df["rule_signal"].value_counts().sort_index())

    if "label" in df.columns:
        signaled = df[df["rule_signal"] != 0].copy()
        if len(signaled) > 0:
            correct = (signaled["rule_signal"] == signaled["label"]).mean()
            print(f"\nRule signal raw directional accuracy: {correct:.4f}")
            print(f"Total rule signals: {len(signaled):,}")
        else:
            print("\nNo rule signals generated.")


def save_entry_dataset(df: pd.DataFrame, config_path: str = "config/config.yaml") -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "entry"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xauusd_1m_entry.parquet"
    df.to_parquet(output_path, index=False)

    print(f"\nSaved entry dataset: {output_path}")


def build_entry_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    df = load_mtf_dataset(config_path)

    out = add_entry_filters(df)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna().reset_index(drop=True)

    print_filter_report(out)
    save_entry_dataset(out, config_path)

    return out


if __name__ == "__main__":
    build_entry_dataset()