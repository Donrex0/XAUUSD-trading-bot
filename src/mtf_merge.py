from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_regime_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)
    regime_dir = Path(config["paths"]["processed_data"]) / "regime"

    data = {}

    for timeframe in config["files"].keys():
        path = regime_dir / f"xauusd_{timeframe}_regime.parquet"

        if not path.exists():
            raise FileNotFoundError(f"Missing regime file: {path}")

        df = pd.read_parquet(path)
        df = df.sort_values("datetime").reset_index(drop=True)
        data[timeframe] = df

        print(f"Loaded {timeframe}: {len(df):,} rows")

    return data


def select_mtf_columns(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    keep_cols: List[str] = [
        "datetime",
        "close",
        "rsi_14",
        "adx_14",
        "atr_14",
        "atr_percentile_100",
        "ema_8",
        "ema_21",
        "ema_55",
        "ema_200",
        "ema_bullish_score",
        "ema_bearish_score",
        "market_regime",
        "trend_direction",
        "structure_trend",
        "bullish_bos",
        "bearish_bos",
        "choch",
        "inside_bullish_ob",
        "inside_bearish_ob",
        "inside_bullish_fvg",
        "inside_bearish_fvg",
        "discount_zone",
        "premium_zone",
        "equilibrium_zone",
        "sweep_reversal_bullish",
        "sweep_reversal_bearish",
    ]

    existing_cols = [c for c in keep_cols if c in df.columns]
    out = df[existing_cols].copy()

    rename_map = {
        col: f"{timeframe}_{col}"
        for col in out.columns
        if col != "datetime"
    }

    out = out.rename(columns=rename_map)
    return out


def merge_higher_timeframes(
    base_df: pd.DataFrame,
    data: Dict[str, pd.DataFrame],
    higher_timeframes: List[str],
) -> pd.DataFrame:
    merged = base_df.sort_values("datetime").reset_index(drop=True)

    for timeframe in higher_timeframes:
        print(f"Merging {timeframe} into base...")

        htf = select_mtf_columns(data[timeframe], timeframe)
        htf = htf.sort_values("datetime").reset_index(drop=True)

        merged = pd.merge_asof(
            merged,
            htf,
            on="datetime",
            direction="backward",
            allow_exact_matches=True,
        )

    return merged


def add_mtf_alignment_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    bullish_cols = [
        "5m_trend_direction",
        "15m_trend_direction",
        "30m_trend_direction",
        "1h_trend_direction",
        "4h_trend_direction",
        "1d_trend_direction",
    ]

    existing = [c for c in bullish_cols if c in out.columns]

    out["mtf_bullish_alignment"] = 0
    out["mtf_bearish_alignment"] = 0

    for col in existing:
        out["mtf_bullish_alignment"] += (out[col] == 1).astype(int)
        out["mtf_bearish_alignment"] += (out[col] == -1).astype(int)

    out["mtf_alignment_strength"] = out[
        ["mtf_bullish_alignment", "mtf_bearish_alignment"]
    ].max(axis=1)

    out["mtf_direction"] = 0
    out.loc[
        out["mtf_bullish_alignment"] > out["mtf_bearish_alignment"],
        "mtf_direction",
    ] = 1
    out.loc[
        out["mtf_bearish_alignment"] > out["mtf_bullish_alignment"],
        "mtf_direction",
    ] = -1

    out["mtf_full_bullish_alignment"] = (
        out["mtf_bullish_alignment"] == len(existing)
    ).astype(int)

    out["mtf_full_bearish_alignment"] = (
        out["mtf_bearish_alignment"] == len(existing)
    ).astype(int)

    return out


def build_mtf_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    data = load_regime_timeframes(config_path)

    base_tf = "1m"
    higher_timeframes = ["5m", "15m", "30m", "1h", "4h", "1d"]

    print("\nPreparing base 1m dataset...")
    base_df = data[base_tf].sort_values("datetime").reset_index(drop=True)

    merged = merge_higher_timeframes(
        base_df=base_df,
        data=data,
        higher_timeframes=higher_timeframes,
    )

    merged = add_mtf_alignment_features(merged)

    before = len(merged)
    merged = merged.dropna().reset_index(drop=True)
    after = len(merged)

    print(f"\nMTF dataset rows before dropna: {before:,}")
    print(f"MTF dataset rows after dropna:  {after:,}")

    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "mtf"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xauusd_1m_mtf.parquet"
    merged.to_parquet(output_path, index=False)

    print(f"\nSaved MTF dataset: {output_path}")

    return merged


if __name__ == "__main__":
    build_mtf_dataset()