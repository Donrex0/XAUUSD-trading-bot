from pathlib import Path

import numpy as np
import pandas as pd
import yaml


START_BALANCE = 50.0
LOT_SIZE = 0.01

SPREAD_PIPS = 3.0
SLIPPAGE_PIPS = 1.0

RISK_PER_TRADE_PCT = 3.0
DAILY_LOSS_LIMIT_PCT = 5.0
WEEKLY_LOSS_LIMIT_PCT = 10.0

RR_RATIO = 2.5
ATR_MULTIPLIER = 1.5

PIP_VALUE_PER_001 = 0.10

COOLDOWN_AFTER_LOSS_MINUTES = 240
MAX_CONSECUTIVE_LOSSES = 3


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_signal_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)

    path = (
        Path(config["paths"]["processed_data"])
        / "signals"
        / "xauusd_1m_signals.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(f"Missing signal dataset: {path}")

    df = pd.read_parquet(path)
    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"Loaded signal dataset: {len(df):,} rows")
    return df


def pip_distance_to_money(pips: float, lot_size: float = LOT_SIZE) -> float:
    return pips * PIP_VALUE_PER_001 * (lot_size / 0.01)


def calculate_fixed_lot_risk(balance: float, sl_pips: float) -> float:
    return pip_distance_to_money(sl_pips, LOT_SIZE)


def get_period_df(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "train":
        out = df[df["datetime"] <= "2023-12-31 23:59:59"].copy()

    elif period == "valid":
        out = df[
            (df["datetime"] > "2023-12-31 23:59:59")
            & (df["datetime"] <= "2024-12-31 23:59:59")
        ].copy()

    elif period == "test":
        out = df[df["datetime"] > "2024-12-31 23:59:59"].copy()

    elif period == "all":
        out = df.copy()

    else:
        raise ValueError("period must be one of: train, valid, test, all")

    return out.sort_values("datetime").reset_index(drop=True)


def run_backtest(
    df: pd.DataFrame,
    lookahead: int = 60,
):
    trades = []

    balance = START_BALANCE
    start_day_balance = START_BALANCE
    start_week_balance = START_BALANCE

    last_trade_exit_idx = -1
    cooldown_until = pd.Timestamp.min

    consecutive_losses = 0

    current_day = None
    current_week = None

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr_14"].to_numpy()
    signals = df["final_signal"].to_numpy()
    datetimes = pd.to_datetime(df["datetime"]).to_numpy()

    for idx in range(len(df)):
        signal = int(signals[idx])

        if signal == 0:
            continue

        now = pd.Timestamp(datetimes[idx])

        day = now.date()
        week = now.isocalendar().week

        if current_day != day:
            current_day = day
            start_day_balance = balance

        if current_week != week:
            current_week = week
            start_week_balance = balance
            consecutive_losses = 0

        daily_drawdown_pct = (
            (balance - start_day_balance) / start_day_balance * 100
            if start_day_balance > 0
            else 0
        )

        weekly_drawdown_pct = (
            (balance - start_week_balance) / start_week_balance * 100
            if start_week_balance > 0
            else 0
        )

        if daily_drawdown_pct <= -DAILY_LOSS_LIMIT_PCT:
            continue

        if weekly_drawdown_pct <= -WEEKLY_LOSS_LIMIT_PCT:
            continue

        if consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
            continue

        if now < cooldown_until:
            continue

        if idx <= last_trade_exit_idx:
            continue

        entry_price = closes[idx]
        atr = atrs[idx]

        if not np.isfinite(atr) or atr <= 0:
            continue

        sl_distance = atr * ATR_MULTIPLIER

        trading_cost_price = (SPREAD_PIPS + SLIPPAGE_PIPS) * 0.01

        if signal == 1:
            entry_price += trading_cost_price
            sl_price = entry_price - sl_distance
            tp_price = entry_price + (sl_distance * RR_RATIO)

        else:
            entry_price -= trading_cost_price
            sl_price = entry_price + sl_distance
            tp_price = entry_price - (sl_distance * RR_RATIO)

        sl_pips = abs(entry_price - sl_price)

        risk_money = calculate_fixed_lot_risk(balance, sl_pips)

        max_allowed_risk = balance * (RISK_PER_TRADE_PCT / 100)

        if risk_money > max_allowed_risk:
            continue

        outcome = 0
        exit_price = entry_price
        exit_idx = idx

        for j in range(1, lookahead + 1):
            future_idx = idx + j

            if future_idx >= len(df):
                break

            future_high = highs[future_idx]
            future_low = lows[future_idx]

            if signal == 1:
                tp_hit = future_high >= tp_price
                sl_hit = future_low <= sl_price
            else:
                tp_hit = future_low <= tp_price
                sl_hit = future_high >= sl_price

            if tp_hit and sl_hit:
                outcome = -1
                exit_price = sl_price
                exit_idx = future_idx
                break

            if tp_hit:
                outcome = 1
                exit_price = tp_price
                exit_idx = future_idx
                break

            if sl_hit:
                outcome = -1
                exit_price = sl_price
                exit_idx = future_idx
                break

        if outcome == 0:
            exit_idx = min(idx + lookahead, len(df) - 1)
            exit_price = closes[exit_idx]

        if signal == 1:
            pnl_pips = exit_price - entry_price
        else:
            pnl_pips = entry_price - exit_price

        pnl_money = pip_distance_to_money(pnl_pips, LOT_SIZE)

        balance += pnl_money

        if pnl_money <= 0:
            consecutive_losses += 1
            cooldown_until = pd.Timestamp(datetimes[exit_idx]) + pd.Timedelta(
                minutes=COOLDOWN_AFTER_LOSS_MINUTES
            )
        else:
            consecutive_losses = 0

        last_trade_exit_idx = exit_idx

        trades.append(
            {
                "entry_time": datetimes[idx],
                "exit_time": datetimes[exit_idx],
                "entry_idx": idx,
                "exit_idx": exit_idx,
                "signal": signal,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "sl_pips": sl_pips,
                "pnl_pips": pnl_pips,
                "pnl_money": pnl_money,
                "balance": balance,
                "outcome": outcome,
                "lot_size": LOT_SIZE,
                "xgb_confidence": df.loc[idx, "xgb_confidence"],
                "signal_score": df.loc[idx, "signal_score"],
            }
        )

    return pd.DataFrame(trades)


def compute_statistics(trades_df: pd.DataFrame):
    if len(trades_df) == 0:
        return {}

    wins = trades_df[trades_df["pnl_money"] > 0]
    losses = trades_df[trades_df["pnl_money"] <= 0]

    gross_profit = wins["pnl_money"].sum()
    gross_loss = abs(losses["pnl_money"].sum())

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    equity = trades_df["balance"]
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max

    stats = {
        "total_trades": len(trades_df),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / len(trades_df),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "net_profit": trades_df["pnl_money"].sum(),
        "starting_balance": START_BALANCE,
        "ending_balance": trades_df["balance"].iloc[-1],
        "max_drawdown_pct": drawdown.min() * 100,
        "avg_win": wins["pnl_money"].mean() if len(wins) else 0,
        "avg_loss": losses["pnl_money"].mean() if len(losses) else 0,
        "expectancy": trades_df["pnl_money"].mean(),
        "avg_rr": abs(wins["pnl_money"].mean() / losses["pnl_money"].mean())
        if len(losses)
        else np.inf,
    }

    return stats


def print_statistics(stats: dict, title: str):
    print(f"\n{title}")
    print("=" * 60)

    if not stats:
        print("No trades.")
        return

    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key:25s}: {value:.4f}")
        else:
            print(f"{key:25s}: {value}")


def save_outputs(
    trades_df: pd.DataFrame,
    stats: dict,
    period: str,
    config_path: str = "config/config.yaml",
):
    config = load_config(config_path)

    output_dir = Path(config["paths"]["logs"]) / "backtests_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    trades_path = output_dir / f"xgb_backtest_{period}_trades.csv"
    stats_path = output_dir / f"xgb_backtest_{period}_stats.csv"

    trades_df.to_csv(trades_path, index=False)
    pd.DataFrame([stats]).to_csv(stats_path, index=False)

    print(f"\nSaved trades: {trades_path}")
    print(f"Saved stats : {stats_path}")


def run_period(df: pd.DataFrame, period: str):
    period_df = get_period_df(df, period)

    print(f"\nRunning period: {period}")
    print(f"Rows: {len(period_df):,}")

    trades_df = run_backtest(period_df, lookahead=60)
    stats = compute_statistics(trades_df)

    print_statistics(stats, f"BACKTEST V2 — {period.upper()}")
    save_outputs(trades_df, stats, period)


def main():
    df = load_signal_dataset()

    for period in ["valid", "test", "all"]:
        run_period(df, period)


if __name__ == "__main__":
    main()