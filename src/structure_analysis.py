from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)
    feature_dir = Path(config["paths"]["processed_data"]) / "features"

    data = {}

    for timeframe in config["files"].keys():
        path = feature_dir / f"xauusd_{timeframe}_features.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature file: {path}")

        df = pd.read_parquet(path)
        data[timeframe] = df
        print(f"Loaded {timeframe}: {len(df):,} rows")

    return data


def detect_swing_points(df: pd.DataFrame, left: int = 3, right: int = 3) -> pd.DataFrame:
    out = df.copy()

    out["swing_high"] = 0
    out["swing_low"] = 0

    high = out["high"]
    low = out["low"]

    swing_high = pd.Series(True, index=out.index)
    swing_low = pd.Series(True, index=out.index)

    for i in range(1, left + 1):
        swing_high &= high > high.shift(i)
        swing_low &= low < low.shift(i)

    for i in range(1, right + 1):
        swing_high &= high > high.shift(-i)
        swing_low &= low < low.shift(-i)

    out.loc[swing_high.fillna(False), "swing_high"] = 1
    out.loc[swing_low.fillna(False), "swing_low"] = 1

    out["last_swing_high"] = out["high"].where(out["swing_high"] == 1).ffill()
    out["last_swing_low"] = out["low"].where(out["swing_low"] == 1).ffill()

    out["dist_to_swing_high"] = out["last_swing_high"] - out["close"]
    out["dist_to_swing_low"] = out["close"] - out["last_swing_low"]

    return out


def detect_bos_choch(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["bullish_bos"] = 0
    out["bearish_bos"] = 0
    out["choch"] = 0
    out["structure_trend"] = 0

    prev_swing_high = out["last_swing_high"].shift(1)
    prev_swing_low = out["last_swing_low"].shift(1)

    out["bullish_bos"] = (out["close"] > prev_swing_high).astype(int)
    out["bearish_bos"] = (out["close"] < prev_swing_low).astype(int)

    trend = np.zeros(len(out), dtype=np.int8)

    current_trend = 0
    choch_values = np.zeros(len(out), dtype=np.int8)

    bullish_bos = out["bullish_bos"].to_numpy()
    bearish_bos = out["bearish_bos"].to_numpy()

    for i in range(len(out)):
        if bullish_bos[i] == 1:
            if current_trend == -1:
                choch_values[i] = 1
            current_trend = 1

        elif bearish_bos[i] == 1:
            if current_trend == 1:
                choch_values[i] = 1
            current_trend = -1

        trend[i] = current_trend

    out["structure_trend"] = trend
    out["choch"] = choch_values

    return out


def detect_fvg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    prev_high = out["high"].shift(1)
    prev_low = out["low"].shift(1)
    next_high = out["high"].shift(-1)
    next_low = out["low"].shift(-1)

    out["bullish_fvg"] = (prev_high < next_low).astype(int)
    out["bearish_fvg"] = (prev_low > next_high).astype(int)

    out["bullish_fvg_low"] = np.where(out["bullish_fvg"] == 1, prev_high, np.nan)
    out["bullish_fvg_high"] = np.where(out["bullish_fvg"] == 1, next_low, np.nan)

    out["bearish_fvg_low"] = np.where(out["bearish_fvg"] == 1, next_high, np.nan)
    out["bearish_fvg_high"] = np.where(out["bearish_fvg"] == 1, prev_low, np.nan)

    out["last_bullish_fvg_low"] = out["bullish_fvg_low"].ffill()
    out["last_bullish_fvg_high"] = out["bullish_fvg_high"].ffill()

    out["last_bearish_fvg_low"] = out["bearish_fvg_low"].ffill()
    out["last_bearish_fvg_high"] = out["bearish_fvg_high"].ffill()

    out["inside_bullish_fvg"] = (
        (out["close"] >= out["last_bullish_fvg_low"])
        & (out["close"] <= out["last_bullish_fvg_high"])
    ).astype(int)

    out["inside_bearish_fvg"] = (
        (out["close"] >= out["last_bearish_fvg_low"])
        & (out["close"] <= out["last_bearish_fvg_high"])
    ).astype(int)

    return out


def detect_order_blocks(df: pd.DataFrame, impulse_atr_mult: float = 3.0) -> pd.DataFrame:
    out = df.copy()

    out["bullish_ob"] = 0
    out["bearish_ob"] = 0

    candle_body = (out["close"] - out["open"]).abs()
    impulse = candle_body > (out["atr_14"] * impulse_atr_mult)

    bullish_impulse = impulse & (out["close"] > out["open"])
    bearish_impulse = impulse & (out["close"] < out["open"])

    previous_bearish = out["close"].shift(1) < out["open"].shift(1)
    previous_bullish = out["close"].shift(1) > out["open"].shift(1)

    out.loc[bullish_impulse & previous_bearish, "bullish_ob"] = 1
    out.loc[bearish_impulse & previous_bullish, "bearish_ob"] = 1

    out["bullish_ob_low"] = np.where(out["bullish_ob"] == 1, out["low"].shift(1), np.nan)
    out["bullish_ob_high"] = np.where(out["bullish_ob"] == 1, out["high"].shift(1), np.nan)

    out["bearish_ob_low"] = np.where(out["bearish_ob"] == 1, out["low"].shift(1), np.nan)
    out["bearish_ob_high"] = np.where(out["bearish_ob"] == 1, out["high"].shift(1), np.nan)

    out["last_bullish_ob_low"] = out["bullish_ob_low"].ffill()
    out["last_bullish_ob_high"] = out["bullish_ob_high"].ffill()

    out["last_bearish_ob_low"] = out["bearish_ob_low"].ffill()
    out["last_bearish_ob_high"] = out["bearish_ob_high"].ffill()

    out["inside_bullish_ob"] = (
        (out["close"] >= out["last_bullish_ob_low"])
        & (out["close"] <= out["last_bullish_ob_high"])
    ).astype(int)

    out["inside_bearish_ob"] = (
        (out["close"] >= out["last_bearish_ob_low"])
        & (out["close"] <= out["last_bearish_ob_high"])
    ).astype(int)

    return out


def detect_liquidity_sweeps(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    prev_swing_high = out["last_swing_high"].shift(1)
    prev_swing_low = out["last_swing_low"].shift(1)

    out["buy_side_sweep"] = (
        (out["high"] > prev_swing_high)
        & (out["close"] < prev_swing_high)
    ).astype(int)

    out["sell_side_sweep"] = (
        (out["low"] < prev_swing_low)
        & (out["close"] > prev_swing_low)
    ).astype(int)

    out["sweep_reversal_bullish"] = (
        (out["sell_side_sweep"] == 1)
        & (out["close"] > out["open"])
        & (out["body_to_range_ratio"] >= 0.6)
    ).astype(int)

    out["sweep_reversal_bearish"] = (
        (out["buy_side_sweep"] == 1)
        & (out["close"] < out["open"])
        & (out["body_to_range_ratio"] >= 0.6)
    ).astype(int)

    return out


def premium_discount_zones(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    swing_range = (out["last_swing_high"] - out["last_swing_low"]).replace(0, np.nan)
    position = (out["close"] - out["last_swing_low"]) / swing_range

    out["swing_position"] = position
    out["discount_zone"] = (position <= 0.25).astype(int)
    out["premium_zone"] = (position >= 0.75).astype(int)
    out["equilibrium_zone"] = ((position > 0.25) & (position < 0.75)).astype(int)

    return out


def add_structure_features(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    out = df.copy()

    if timeframe in ["1m", "5m"]:
        left, right = 5, 5
    elif timeframe in ["15m", "30m", "1h"]:
        left, right = 4, 4
    else:
        left, right = 3, 3

    out = detect_swing_points(out, left=left, right=right)
    out = detect_bos_choch(out)
    out = detect_fvg(out)
    out = detect_order_blocks(out)
    out = detect_liquidity_sweeps(out)
    out = premium_discount_zones(out)

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def save_structure_timeframes(
    data: Dict[str, pd.DataFrame],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "structure"
    output_dir.mkdir(parents=True, exist_ok=True)

    for timeframe, df in data.items():
        output_path = output_dir / f"xauusd_{timeframe}_structure.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved structure {timeframe}: {output_path}")


def build_structure_for_all_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    data = load_feature_timeframes(config_path)

    structured = {}

    for timeframe, df in data.items():
        print(f"\nBuilding structure features for {timeframe}...")
        out = add_structure_features(df, timeframe)

        before = len(out)

        critical_cols = [
            "datetime", "open", "high", "low", "close", "volume",
            "atr_14", "rsi_14", "ema_8", "ema_21", "ema_55", "ema_200"
        ]

        out = out.dropna(subset=critical_cols).reset_index(drop=True)

        optional_cols = out.columns.difference(critical_cols)
        out[optional_cols] = out[optional_cols].fillna(0)

        after = len(out)

        print(f"{timeframe}: dropped {before - after:,} rows")
        print(f"{timeframe}: final rows {after:,}")

        structured[timeframe] = out

    save_structure_timeframes(structured, config_path)
    return structured


if __name__ == "__main__":
    build_structure_for_all_timeframes()