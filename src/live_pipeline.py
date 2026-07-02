import time
from pathlib import Path

import joblib
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yaml

from feature_engineering import add_all_features
from structure_analysis import add_structure_features
from regime_detector import add_market_regime
from entry_filter import add_entry_filters
from signal_fusion import add_quality_scores, add_signal_scores
from risk_manager import RiskManager
from mt5_executor import MT5Executor


TIMEFRAME_MAP = {
    "1m": mt5.TIMEFRAME_M1,
    "5m": mt5.TIMEFRAME_M5,
    "15m": mt5.TIMEFRAME_M15,
    "30m": mt5.TIMEFRAME_M30,
    "1h": mt5.TIMEFRAME_H1,
    "4h": mt5.TIMEFRAME_H4,
    "1d": mt5.TIMEFRAME_D1,
}


HISTORY_BARS = {
    "1m": 1500,
    "5m": 1000,
    "15m": 800,
    "30m": 600,
    "1h": 500,
    "4h": 400,
    "1d": 300,
}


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


def load_model(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    model_path = Path(config["paths"]["models"]) / "xgboost_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    return joblib.load(model_path)


def fetch_mt5_rates(symbol: str, timeframe_name: str) -> pd.DataFrame:
    timeframe = TIMEFRAME_MAP[timeframe_name]
    count = HISTORY_BARS[timeframe_name]

    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)

    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates returned for {symbol} {timeframe_name}")

    df = pd.DataFrame(rates)

    df["datetime"] = pd.to_datetime(df["time"], unit="s")

    df = df.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "volume",
        }
    )

    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    df["timeframe"] = timeframe_name

    return df.sort_values("datetime").reset_index(drop=True)


def build_live_timeframe_features(symbol: str, timeframe: str) -> pd.DataFrame:
    df = fetch_mt5_rates(symbol, timeframe)

    df = add_all_features(df)
    df = df.dropna().reset_index(drop=True)

    df = add_structure_features(df, timeframe)

    critical_cols = [
        "datetime",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "atr_14",
        "rsi_14",
        "ema_8",
        "ema_21",
        "ema_55",
        "ema_200",
    ]

    df = df.dropna(subset=critical_cols).reset_index(drop=True)

    optional_cols = df.columns.difference(critical_cols)
    df[optional_cols] = df[optional_cols].fillna(0)

    df = add_market_regime(df)

    return df


def select_mtf_columns(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    keep_cols = [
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

    existing = [c for c in keep_cols if c in df.columns]
    out = df[existing].copy()

    rename_map = {
        col: f"{timeframe}_{col}"
        for col in out.columns
        if col != "datetime"
    }

    return out.rename(columns=rename_map)


def add_mtf_alignment_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df

    trend_cols = [
        "5m_trend_direction",
        "15m_trend_direction",
        "30m_trend_direction",
        "1h_trend_direction",
        "4h_trend_direction",
        "1d_trend_direction",
    ]

    existing = [c for c in trend_cols if c in out.columns]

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


def build_live_mtf_dataset(symbol: str) -> pd.DataFrame:
    data = {}

    for timeframe in ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]:
        print(f"Building live features for {timeframe}...")
        data[timeframe] = build_live_timeframe_features(symbol, timeframe)

    base = data["1m"].sort_values("datetime").reset_index(drop=True)

    for timeframe in ["5m", "15m", "30m", "1h", "4h", "1d"]:
        htf = select_mtf_columns(data[timeframe], timeframe)
        htf = htf.sort_values("datetime").reset_index(drop=True)

        base = pd.merge_asof(
            base,
            htf,
            on="datetime",
            direction="backward",
            allow_exact_matches=True,
        )

    base = add_mtf_alignment_features(base)

    base = base.replace([np.inf, -np.inf], np.nan)
    base = base.fillna(0)

    return base


def add_model_prediction(df: pd.DataFrame, model, feature_cols: list[str]) -> pd.DataFrame:
    out = df

    latest = out.tail(1).copy()

    missing_cols = [c for c in feature_cols if c not in latest.columns]

    for col in missing_cols:
        latest[col] = 0.0

    X = latest[feature_cols].astype(np.float32)

    probs = model.predict_proba(X)[0]

    out.loc[out.index[-1], "xgb_sell_prob"] = float(probs[CLASS_SELL])
    out.loc[out.index[-1], "xgb_hold_prob"] = float(probs[CLASS_HOLD])
    out.loc[out.index[-1], "xgb_buy_prob"] = float(probs[CLASS_BUY])

    out.loc[out.index[-1], "xgb_confidence"] = float(np.max(probs))

    if probs[CLASS_BUY] > probs[CLASS_SELL] and probs[CLASS_BUY] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "xgb_direction"] = 1
    elif probs[CLASS_SELL] > probs[CLASS_BUY] and probs[CLASS_SELL] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "xgb_direction"] = -1
    else:
        out.loc[out.index[-1], "xgb_direction"] = 0

    return out


def evaluate_latest_signal(df: pd.DataFrame) -> pd.Series:
    latest = df.tail(1).copy()

    latest = add_quality_scores(latest)
    latest = add_signal_scores(
        latest,
        xgb_threshold=0.70,
        final_threshold=0.78,
    )

    return latest.iloc[-1]


def run_once():
    config = load_config()
    symbol = config["project"]["symbol"]

    executor = MT5Executor()

    if not executor.connect():
        return

    try:
        if not executor.ensure_symbol():
            return

        if not executor.market_is_open():
            return

        if not executor.spread_ok():
            return

        model = load_model()
        feature_cols = load_feature_columns()

        live_df = build_live_mtf_dataset(symbol)

        live_df = add_entry_filters(live_df)
        live_df = add_model_prediction(live_df, model, feature_cols)

        signal_row = evaluate_latest_signal(live_df)

        final_signal = int(signal_row["final_signal"])

        print("\nLIVE SIGNAL CHECK")
        print("=" * 60)
        print(f"Time: {signal_row['datetime']}")
        print(f"Final signal: {final_signal}")
        print(f"XGB buy prob: {signal_row['xgb_buy_prob']:.4f}")
        print(f"XGB sell prob: {signal_row['xgb_sell_prob']:.4f}")
        print(f"XGB confidence: {signal_row['xgb_confidence']:.4f}")
        print(f"Signal score: {signal_row['signal_score']:.4f}")

        if final_signal == 0:
            print("No trade.")
            return

        rm = RiskManager()

        trade = rm.compute_trade_levels(
            signal=final_signal,
            entry_price=float(signal_row["close"]),
            atr_value=float(signal_row["atr_14"]),
        )

        if trade is None:
            print("Risk manager rejected trade.")
            return

        print("\nTRADE APPROVED")
        print("=" * 60)
        print(trade)

        result = executor.send_market_order(
            signal=final_signal,
            sl_price=trade.stop_loss,
            tp_price=trade.tp2,
        )

        print(result)

    finally:
        executor.shutdown()


def run_loop(poll_seconds: int = 60):
    last_candle_time = None

    while True:
        try:
            config = load_config()
            symbol = config["project"]["symbol"]

            executor = MT5Executor()

            if not executor.connect():
                time.sleep(poll_seconds)
                continue

            latest_rates = mt5.copy_rates_from_pos(
                symbol,
                mt5.TIMEFRAME_M1,
                0,
                2,
            )

            executor.shutdown()

            if latest_rates is None or len(latest_rates) < 2:
                time.sleep(poll_seconds)
                continue

            latest_closed_time = pd.to_datetime(
                latest_rates[-2]["time"],
                unit="s",
            )

            if latest_closed_time != last_candle_time:
                last_candle_time = latest_closed_time
                print(f"\nNew closed candle: {latest_closed_time}")
                run_once()

            time.sleep(poll_seconds)

        except KeyboardInterrupt:
            print("Live loop stopped by user.")
            break

        except Exception as e:
            print(f"Live loop error: {e}")
            time.sleep(poll_seconds)


if __name__ == "__main__":
    run_once()