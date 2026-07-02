from pathlib import Path
from typing import Dict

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


def load_labeled_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)
    labeled_dir = Path(config["paths"]["processed_data"]) / "labeled"

    data = {}

    for timeframe in config["files"].keys():
        path = labeled_dir / f"xauusd_{timeframe}_labeled.parquet"

        if not path.exists():
            raise FileNotFoundError(f"Missing labeled file: {path}")

        df = pd.read_parquet(path)
        data[timeframe] = df
        print(f"Loaded {timeframe}: {len(df):,} rows")

    return data


def add_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ema_cross_count_20"] = (
        np.sign(out["close"] - out["ema_21"])
        .diff()
        .abs()
        .rolling(20)
        .sum()
        .fillna(0)
    )

    bullish_ribbon = (
        (out["ema_8"] > out["ema_21"])
        & (out["ema_21"] > out["ema_55"])
        & (out["ema_55"] > out["ema_200"])
    )

    bearish_ribbon = (
        (out["ema_8"] < out["ema_21"])
        & (out["ema_21"] < out["ema_55"])
        & (out["ema_55"] < out["ema_200"])
    )

    trending = (
        (out["adx_14"] > 25)
        & (bullish_ribbon | bearish_ribbon)
    )

    ranging = (
        (out["adx_14"] < 20)
        & (out["bb_percent_b"] >= 0)
        & (out["bb_percent_b"] <= 1)
        & (out["atr_percentile_100"] < 70)
    )

    high_volatility = out["atr_percentile_100"] > 80

    choppy = (
        (out["adx_14"] < 25)
        & (out["atr_percentile_100"] < 40)
        & (out["ema_cross_count_20"] > 4)
    )

    out["market_regime"] = REGIME_RANGING

    out.loc[trending, "market_regime"] = REGIME_TRENDING
    out.loc[ranging, "market_regime"] = REGIME_RANGING
    out.loc[high_volatility, "market_regime"] = REGIME_HIGH_VOLATILITY
    out.loc[choppy, "market_regime"] = REGIME_CHOPPY

    out["regime_name"] = out["market_regime"].map(
        {
            REGIME_TRENDING: "TRENDING",
            REGIME_RANGING: "RANGING",
            REGIME_HIGH_VOLATILITY: "HIGH_VOLATILITY",
            REGIME_CHOPPY: "CHOPPY",
        }
    )

    out["trend_direction"] = 0
    out.loc[bullish_ribbon, "trend_direction"] = 1
    out.loc[bearish_ribbon, "trend_direction"] = -1

    return out


def save_regime_timeframes(
    data: Dict[str, pd.DataFrame],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "regime"
    output_dir.mkdir(parents=True, exist_ok=True)

    for timeframe, df in data.items():
        output_path = output_dir / f"xauusd_{timeframe}_regime.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved regime {timeframe}: {output_path}")


def build_regimes_for_all_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    data = load_labeled_timeframes(config_path)

    regime_data = {}

    for timeframe, df in data.items():
        print(f"\nBuilding regimes for {timeframe}...")

        out = add_market_regime(df)

        counts = out["regime_name"].value_counts()
        print(counts)

        regime_data[timeframe] = out

    save_regime_timeframes(regime_data, config_path)
    return regime_data


if __name__ == "__main__":
    build_regimes_for_all_timeframes()