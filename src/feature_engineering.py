from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()

    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def macd(close: pd.Series):
    ema_12 = ema(close, 12)
    ema_26 = ema(close, 26)
    macd_line = ema_12 - ema_26
    signal = ema(macd_line, 9)
    hist = macd_line - signal
    return macd_line, signal, hist


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()

    upper = middle + std_mult * std
    lower = middle - std_mult * std
    width = (upper - lower) / middle.replace(0, np.nan)
    percent_b = (close - lower) / (upper - lower).replace(0, np.nan)

    return upper, lower, width, percent_b


def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3):
    lowest_low = df["low"].rolling(k_period).min()
    highest_high = df["high"].rolling(k_period).max()

    k = 100 * (df["close"] - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(d_period).mean()

    return k, d


def adx(df: pd.DataFrame, period: int = 14):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_value = tr.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_value.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_value.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_value = dx.ewm(alpha=1 / period, adjust=False).mean()

    return adx_value, plus_di, minus_di


def add_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    candle_range = (out["high"] - out["low"]).replace(0, np.nan)
    body = (out["close"] - out["open"]).abs()

    out["log_return"] = np.log(out["close"] / out["close"].shift())
    out["pct_return"] = out["close"].pct_change()

    out["candle_body"] = body
    out["candle_range"] = candle_range
    out["upper_wick"] = out["high"] - out[["open", "close"]].max(axis=1)
    out["lower_wick"] = out[["open", "close"]].min(axis=1) - out["low"]

    out["upper_wick_ratio"] = out["upper_wick"] / candle_range
    out["lower_wick_ratio"] = out["lower_wick"] / candle_range
    out["body_to_range_ratio"] = body / candle_range

    out["higher_high"] = (out["high"] > out["high"].shift()).astype(int)
    out["lower_low"] = (out["low"] < out["low"].shift()).astype(int)

    out["inside_bar"] = (
        (out["high"] < out["high"].shift())
        & (out["low"] > out["low"].shift())
    ).astype(int)

    prev_body_high = out[["open", "close"]].shift().max(axis=1)
    prev_body_low = out[["open", "close"]].shift().min(axis=1)
    curr_body_high = out[["open", "close"]].max(axis=1)
    curr_body_low = out[["open", "close"]].min(axis=1)

    out["bullish_engulfing"] = (
        (out["close"] > out["open"])
        & (out["close"].shift() < out["open"].shift())
        & (curr_body_high > prev_body_high)
        & (curr_body_low < prev_body_low)
    ).astype(int)

    out["bearish_engulfing"] = (
        (out["close"] < out["open"])
        & (out["close"].shift() > out["open"].shift())
        & (curr_body_high > prev_body_high)
        & (curr_body_low < prev_body_low)
    ).astype(int)

    out["doji"] = (out["body_to_range_ratio"] < 0.1).astype(int)

    out["bullish_pinbar"] = (
        (out["lower_wick"] > 2 * body)
        & (out["close"] > out["open"])
    ).astype(int)

    out["bearish_pinbar"] = (
        (out["upper_wick"] > 2 * body)
        & (out["close"] < out["open"])
    ).astype(int)

    return out


def add_indicator_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["rsi_14"] = rsi(out["close"], 14)
    out["rsi_7"] = rsi(out["close"], 7)
    out["rsi_14_slope_3"] = out["rsi_14"].diff(3)

    out["macd_line"], out["macd_signal"], out["macd_hist"] = macd(out["close"])
    out["macd_hist_slope"] = out["macd_hist"].diff()

    out["atr_14"] = atr(out, 14)
    out["atr_7"] = atr(out, 7)

    out["atr_percentile_100"] = (
        out["atr_14"]
        .rolling(100)
        .rank(pct=True)
        .mul(100)
    )

    (
        out["bb_upper"],
        out["bb_lower"],
        out["bb_width"],
        out["bb_percent_b"],
    ) = bollinger_bands(out["close"], 20, 2.0)

    out["adx_14"], out["plus_di_14"], out["minus_di_14"] = adx(out, 14)

    out["stoch_k"], out["stoch_d"] = stochastic(out, 14, 3)

    for period in [8, 21, 55, 200]:
        out[f"ema_{period}"] = ema(out["close"], period)
        out[f"dist_ema_{period}_pct"] = (
            (out["close"] - out[f"ema_{period}"])
            / out[f"ema_{period}"].replace(0, np.nan)
        )

    out["ema_bullish_score"] = (
        (out["ema_8"] > out["ema_21"]).astype(int)
        + (out["ema_21"] > out["ema_55"]).astype(int)
        + (out["ema_55"] > out["ema_200"]).astype(int)
    )

    out["ema_bearish_score"] = (
        (out["ema_8"] < out["ema_21"]).astype(int)
        + (out["ema_21"] < out["ema_55"]).astype(int)
        + (out["ema_55"] < out["ema_200"]).astype(int)
    )

    out["volume_mean_20"] = out["volume"].rolling(20).mean()
    out["volume_ratio"] = out["volume"] / out["volume_mean_20"].replace(0, np.nan)
    out["volume_zscore_20"] = (
        (out["volume"] - out["volume_mean_20"])
        / out["volume"].rolling(20).std().replace(0, np.nan)
    )

    return out


def add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    hour = out["datetime"].dt.hour
    minute = out["datetime"].dt.minute

    out["hour"] = hour
    out["day_of_week"] = out["datetime"].dt.dayofweek
    out["is_monday"] = (out["day_of_week"] == 0).astype(int)
    out["is_friday"] = (out["day_of_week"] == 4).astype(int)

    london_start = 7 * 60
    london_end = 8 * 60 + 30
    ny_start = 13 * 60
    ny_end = 14 * 60 + 30

    minutes = hour * 60 + minute

    out["is_london_window"] = (
        (minutes >= london_start) & (minutes <= london_end)
    ).astype(int)

    out["is_ny_window"] = (
        (minutes >= ny_start) & (minutes <= ny_end)
    ).astype(int)

    out["session_flag"] = 0
    out.loc[out["is_london_window"] == 1, "session_flag"] = 1
    out.loc[out["is_ny_window"] == 1, "session_flag"] = 2

    out["is_first_30m_london"] = (
        (minutes >= london_start) & (minutes < london_start + 30)
    ).astype(int)

    out["is_first_30m_ny"] = (
        (minutes >= ny_start) & (minutes < ny_start + 30)
    ).astype(int)

    return out


def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_price_action_features(df)
    df = add_indicator_features(df)
    df = add_session_features(df)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def load_processed_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)
    processed_dir = Path(config["paths"]["processed_data"])

    data = {}

    for timeframe in config["files"].keys():
        path = processed_dir / f"xauusd_{timeframe}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing processed parquet: {path}")

        data[timeframe] = pd.read_parquet(path)
        print(f"Loaded {timeframe}: {len(data[timeframe]):,} rows")

    return data


def save_feature_timeframes(
    data: Dict[str, pd.DataFrame],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    for timeframe, df in data.items():
        output_path = output_dir / f"xauusd_{timeframe}_features.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved features {timeframe}: {output_path}")


def build_features_for_all_timeframes(
    config_path: str = "config/config.yaml",
) -> Dict[str, pd.DataFrame]:
    data = load_processed_timeframes(config_path)

    featured = {}

    for timeframe, df in data.items():
        print(f"\nBuilding features for {timeframe}...")
        features = add_all_features(df)

        before = len(features)
        features = features.dropna().reset_index(drop=True)
        after = len(features)

        print(f"{timeframe}: dropped {before - after:,} warmup/NaN rows")
        print(f"{timeframe}: final rows {after:,}")

        featured[timeframe] = features

    save_feature_timeframes(featured, config_path)
    return featured


if __name__ == "__main__":
    build_features_for_all_timeframes()