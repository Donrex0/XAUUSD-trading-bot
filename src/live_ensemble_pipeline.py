import json
import time
from pathlib import Path

import joblib
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from feature_engineering import add_all_features
from structure_analysis import add_structure_features
from regime_detector import add_market_regime
from entry_filter import add_entry_filters
from risk_manager import RiskManager
from mt5_executor import MT5Executor
from trade_journal import TradeJournal


CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2

XGB_THRESHOLD = 0.55
LSTM_THRESHOLD = 0.25
FINAL_CONFIDENCE_THRESHOLD = 0.55

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden1=256, hidden2=128, hidden3=64, dropout=0.35, num_classes=3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.lstm3 = nn.LSTM(input_size=hidden2, hidden_size=hidden3, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden3, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_columns():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "ml" / "feature_columns.txt"
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f.readlines()]


def load_lstm_features():
    config = load_config()
    path = Path(config["paths"]["processed_data"]) / "sequences" / "lstm_features.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_models():
    config = load_config()
    xgb_path = Path(config["paths"]["models"]) / "xgboost_model.pkl"
    lstm_path = Path(config["paths"]["models"]) / "lstm_model.pt"

    xgb_model = joblib.load(xgb_path)

    lstm_features = load_lstm_features()
    lstm_model = LSTMModel(input_size=len(lstm_features)).to(DEVICE)
    lstm_model.load_state_dict(torch.load(lstm_path, map_location=DEVICE))
    lstm_model.eval()

    return xgb_model, lstm_model


def fetch_mt5_rates(symbol: str, timeframe_name: str) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(
        symbol,
        TIMEFRAME_MAP[timeframe_name],
        1,
        HISTORY_BARS[timeframe_name],
    )

    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates returned for {symbol} {timeframe_name}")

    df = pd.DataFrame(rates)
    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    df = df.rename(columns={"tick_volume": "volume"})
    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    df["timeframe"] = timeframe_name
    return df.sort_values("datetime").reset_index(drop=True)


def build_live_timeframe_features(symbol: str, timeframe: str) -> pd.DataFrame:
    df = fetch_mt5_rates(symbol, timeframe)
    df = add_all_features(df)
    df = df.dropna().reset_index(drop=True)
    df = add_structure_features(df, timeframe)

    critical_cols = [
        "datetime", "open", "high", "low", "close", "volume",
        "atr_14", "rsi_14", "ema_8", "ema_21", "ema_55", "ema_200",
    ]

    df = df.dropna(subset=critical_cols).reset_index(drop=True)
    optional_cols = df.columns.difference(critical_cols)
    df[optional_cols] = df[optional_cols].fillna(0)
    df = add_market_regime(df)

    return df


def select_mtf_columns(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    keep_cols = [
        "datetime", "close", "rsi_14", "adx_14", "atr_14", "atr_percentile_100",
        "ema_8", "ema_21", "ema_55", "ema_200",
        "ema_bullish_score", "ema_bearish_score",
        "market_regime", "trend_direction", "structure_trend",
        "bullish_bos", "bearish_bos", "choch",
        "inside_bullish_ob", "inside_bearish_ob",
        "inside_bullish_fvg", "inside_bearish_fvg",
        "discount_zone", "premium_zone", "equilibrium_zone",
        "sweep_reversal_bullish", "sweep_reversal_bearish",
    ]

    existing = [c for c in keep_cols if c in df.columns]
    out = df[existing].copy()
    rename_map = {col: f"{timeframe}_{col}" for col in out.columns if col != "datetime"}
    return out.rename(columns=rename_map)


def add_mtf_alignment_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df

    trend_cols = [
        "5m_trend_direction", "15m_trend_direction", "30m_trend_direction",
        "1h_trend_direction", "4h_trend_direction", "1d_trend_direction",
    ]

    existing = [c for c in trend_cols if c in out.columns]

    out["mtf_bullish_alignment"] = 0
    out["mtf_bearish_alignment"] = 0

    for col in existing:
        out["mtf_bullish_alignment"] += (out[col] == 1).astype(int)
        out["mtf_bearish_alignment"] += (out[col] == -1).astype(int)

    out["mtf_alignment_strength"] = out[["mtf_bullish_alignment", "mtf_bearish_alignment"]].max(axis=1)
    out["mtf_direction"] = 0

    out.loc[out["mtf_bullish_alignment"] > out["mtf_bearish_alignment"], "mtf_direction"] = 1
    out.loc[out["mtf_bearish_alignment"] > out["mtf_bullish_alignment"], "mtf_direction"] = -1

    out["mtf_full_bullish_alignment"] = (out["mtf_bullish_alignment"] == len(existing)).astype(int)
    out["mtf_full_bearish_alignment"] = (out["mtf_bearish_alignment"] == len(existing)).astype(int)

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
    base = base.replace([np.inf, -np.inf], np.nan).fillna(0)

    return base


def add_xgb_prediction(df, xgb_model, feature_cols):
    out = df
    latest = out.tail(1).copy()

    for col in feature_cols:
        if col not in latest.columns:
            latest[col] = 0.0

    X = latest[feature_cols].astype(np.float32)
    probs = xgb_model.predict_proba(X)[0]

    out.loc[out.index[-1], "xgb_sell_prob"] = float(probs[CLASS_SELL])
    out.loc[out.index[-1], "xgb_hold_prob"] = float(probs[CLASS_HOLD])
    out.loc[out.index[-1], "xgb_buy_prob"] = float(probs[CLASS_BUY])
    out.loc[out.index[-1], "xgb_confidence"] = float(np.max(probs))

    if probs[CLASS_BUY] >= XGB_THRESHOLD and probs[CLASS_BUY] > probs[CLASS_SELL] and probs[CLASS_BUY] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "xgb_vote"] = 1
    elif probs[CLASS_SELL] >= XGB_THRESHOLD and probs[CLASS_SELL] > probs[CLASS_BUY] and probs[CLASS_SELL] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "xgb_vote"] = -1
    else:
        out.loc[out.index[-1], "xgb_vote"] = 0

    return out


def add_lstm_prediction(df, lstm_model, lstm_features, seq_len=80):
    out = df

    if len(out) < seq_len:
        out.loc[out.index[-1], "lstm_vote"] = 0
        return out

    latest_seq = out.tail(seq_len).copy()

    for col in lstm_features:
        if col not in latest_seq.columns:
            latest_seq[col] = 0.0

    X = latest_seq[lstm_features].astype(np.float32).to_numpy()
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - mean) / std

    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = lstm_model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    out.loc[out.index[-1], "lstm_sell_prob"] = float(probs[CLASS_SELL])
    out.loc[out.index[-1], "lstm_hold_prob"] = float(probs[CLASS_HOLD])
    out.loc[out.index[-1], "lstm_buy_prob"] = float(probs[CLASS_BUY])
    out.loc[out.index[-1], "lstm_confidence"] = float(np.max(probs))

    if probs[CLASS_BUY] >= LSTM_THRESHOLD and probs[CLASS_BUY] > probs[CLASS_SELL] and probs[CLASS_BUY] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "lstm_vote"] = 1
    elif probs[CLASS_SELL] >= LSTM_THRESHOLD and probs[CLASS_SELL] > probs[CLASS_BUY] and probs[CLASS_SELL] > probs[CLASS_HOLD]:
        out.loc[out.index[-1], "lstm_vote"] = -1
    else:
        out.loc[out.index[-1], "lstm_vote"] = 0

    return out

def evaluate_ensemble_signal(df):
    latest = df.iloc[-1]

    xgb_buy = float(latest["xgb_buy_prob"])
    xgb_sell = float(latest["xgb_sell_prob"])

    lstm_buy = float(latest["lstm_buy_prob"])
    lstm_sell = float(latest["lstm_sell_prob"])

    # Strong XGB-only BUY
    if xgb_buy >= 0.50 and xgb_buy > xgb_sell:
        return 1, xgb_buy

    # Strong XGB-only SELL
    if xgb_sell >= 0.50 and xgb_sell > xgb_buy:
        return -1, xgb_sell

    # XGB BUY with small LSTM support
    if xgb_buy >= 0.55 and lstm_buy >= 0.25 and xgb_buy > xgb_sell:
        confidence = (xgb_buy * 0.70) + (lstm_buy * 0.30)
        return 1, confidence

    # XGB SELL with small LSTM support
    if xgb_sell >= 0.55 and lstm_sell >= 0.25 and xgb_sell > xgb_buy:
        confidence = (xgb_sell * 0.70) + (lstm_sell * 0.30)
        return -1, confidence

    return 0, 0.0

def run_once():
    config = load_config()
    symbol = config["project"]["symbol"]

    executor = MT5Executor()
    journal = TradeJournal()

    if not executor.connect():
        journal.log(event="MT5_CONNECT_FAILED", symbol=symbol, message="MT5 connection failed")
        return

    try:
        if not executor.ensure_symbol():
            journal.log(event="SYMBOL_FAILED", symbol=symbol, message="Symbol not available")
            return

        if not executor.market_is_open():
            journal.log(event="MARKET_CLOSED", symbol=symbol, message="Market closed or tick stale")
            return

        spread = executor.get_spread_pips()

        if not executor.spread_ok():
            journal.log(event="SPREAD_BLOCK", symbol=symbol, spread_pips=spread, message="Spread too high")
            return

        xgb_model, lstm_model = load_models()
        feature_cols = load_feature_columns()
        lstm_features = load_lstm_features()

        live_df = build_live_mtf_dataset(symbol)
        live_df = add_entry_filters(live_df)
        live_df = add_xgb_prediction(live_df, xgb_model, feature_cols)
        live_df = add_lstm_prediction(live_df, lstm_model, lstm_features)

        final_signal, ensemble_confidence = evaluate_ensemble_signal(live_df)
        latest = live_df.iloc[-1]

        print("\nLIVE XGB + LSTM ENSEMBLE CHECK")
        print("=" * 70)
        print(f"Time: {latest['datetime']}")
        print(f"XGB vote: {int(latest['xgb_vote'])}")
        print(f"LSTM vote: {int(latest['lstm_vote'])}")
        print(f"XGB buy/sell: {latest['xgb_buy_prob']:.4f} / {latest['xgb_sell_prob']:.4f}")
        print(f"LSTM buy/sell: {latest['lstm_buy_prob']:.4f} / {latest['lstm_sell_prob']:.4f}")
        print(f"Final signal: {final_signal}")
        print(f"Ensemble confidence: {ensemble_confidence:.4f}")

        journal.log_analysis(
            analysis_time=latest["datetime"],
            symbol=symbol,
            final_signal=final_signal,
            xgb_vote=int(latest["xgb_vote"]),
            lstm_vote=int(latest["lstm_vote"]),
            xgb_buy_prob=float(latest["xgb_buy_prob"]),
            xgb_sell_prob=float(latest["xgb_sell_prob"]),
            xgb_hold_prob=float(latest["xgb_hold_prob"]),
            lstm_buy_prob=float(latest["lstm_buy_prob"]),
            lstm_sell_prob=float(latest["lstm_sell_prob"]),
            lstm_hold_prob=float(latest["lstm_hold_prob"]),
            ensemble_confidence=ensemble_confidence,
            spread_pips=spread,
            filter_session=int(latest["filter_session"]),
            filter_base_regime_ok=int(latest["filter_base_regime_ok"]),
            filter_htf_regime_ok=int(latest["filter_htf_regime_ok"]),
            message="No trade" if final_signal == 0 else "Trade candidate",
        )


        if final_signal == 0:
            print("No ensemble trade.")
            return

        rm = RiskManager()

        trade = rm.compute_trade_levels(
            signal=final_signal,
            entry_price=float(latest["close"]),
            atr_value=float(latest["atr_14"]),
        )

        if trade is None:
            journal.log_trade(
               symbol=symbol,
               signal=final_signal,
               retcode="risk_rejected",
               broker_message="Risk manager rejected trade",
            )
            print("Risk manager rejected trade.")
            return

        print("\nENSEMBLE TRADE APPROVED")
        print("=" * 70)
        print(trade)

        result = executor.send_market_order(
            signal=final_signal,
            sl_price=trade.stop_loss,
            tp_price=trade.tp2,
        )

        journal.log_trade(
            symbol=symbol,
            signal=final_signal,
            entry_price=trade.entry,
            sl=trade.stop_loss,
            tp=trade.tp2,
            lot_size=trade.position_size,
            xgb_vote=int(latest["xgb_vote"]),
            lstm_vote=int(latest["lstm_vote"]),
            xgb_buy_prob=float(latest["xgb_buy_prob"]),
            xgb_sell_prob=float(latest["xgb_sell_prob"]),
            xgb_hold_prob=float(latest["xgb_hold_prob"]),
            lstm_buy_prob=float(latest["lstm_buy_prob"]),
            lstm_sell_prob=float(latest["lstm_sell_prob"]),
            lstm_hold_prob=float(latest["lstm_hold_prob"]),
            ensemble_confidence=ensemble_confidence,
            spread_pips=spread,
            ticket=getattr(result, "order", ""),
            retcode=getattr(result, "retcode", ""),
            broker_message=getattr(result, "comment", ""),
        )

    except Exception as e:
        journal.log_analysis(
            symbol=symbol,
            message=f"ERROR: {str(e)}",
        )
        raise

    finally:
        executor.shutdown()


def run_loop(poll_seconds=60):
    last_closed_candle = None

    while True:
        try:
            executor = MT5Executor()

            if not executor.connect():
                time.sleep(poll_seconds)
                continue

            config = load_config()
            symbol = config["project"]["symbol"]

            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 2)
            executor.shutdown()

            if rates is None or len(rates) < 2:
                time.sleep(poll_seconds)
                continue

            closed_time = pd.to_datetime(rates[-2]["time"], unit="s")

            if closed_time != last_closed_candle:
                last_closed_candle = closed_time
                print(f"\nNew closed candle: {closed_time}")
                run_once()

            time.sleep(poll_seconds)

        except KeyboardInterrupt:
            print("Live ensemble bot stopped.")
            break

        except Exception as e:
            print(f"Live ensemble loop error: {e}")
            time.sleep(poll_seconds)


if __name__ == "__main__":
    run_loop()