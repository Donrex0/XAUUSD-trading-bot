from pathlib import Path

import numpy as np
import pandas as pd
import yaml


START_BALANCE = 50.0
LOT_SIZE = 0.01

SPREAD_PIPS = 3.0
SLIPPAGE_PIPS = 1.0

RISK_PER_TRADE_PCT = 3.0

RR_RATIO = 2.5

ATR_MULTIPLIER = 1.5

PIP_VALUE_PER_001 = 0.10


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

    print(f"Loaded signal dataset: {len(df):,} rows")

    return df


def pip_distance_to_money(pips: float) -> float:
    return pips * PIP_VALUE_PER_001


def calculate_position_size(balance: float, sl_pips: float) -> float:
    risk_amount = balance * (RISK_PER_TRADE_PCT / 100)

    if sl_pips <= 0:
        return 0.0

    lots = risk_amount / (sl_pips * PIP_VALUE_PER_001)

    return max(min(lots, 0.01), 0.01)


def run_backtest(
    df: pd.DataFrame,
    lookahead: int = 60,
):
    trades = []

    balance = START_BALANCE
    equity_curve = []

    signal_df = df[df["final_signal"] != 0].copy()

    print(f"Signals to test: {len(signal_df):,}")

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr_14"].to_numpy()

    datetimes = df["datetime"].to_numpy()

    for idx in signal_df.index:
        signal = int(df.loc[idx, "final_signal"])

        entry_price = closes[idx]

        atr = atrs[idx]

        if not np.isfinite(atr) or atr <= 0:
            continue

        sl_distance = atr * ATR_MULTIPLIER

        # spread/slippage cost
        total_cost = (SPREAD_PIPS + SLIPPAGE_PIPS) * 0.01

        if signal == 1:
            entry_price += total_cost
            sl_price = entry_price - sl_distance
            tp_price = entry_price + (sl_distance * RR_RATIO)

        else:
            entry_price -= total_cost
            sl_price = entry_price + sl_distance
            tp_price = entry_price - (sl_distance * RR_RATIO)

        sl_pips = abs(entry_price - sl_price)

        lot_size = calculate_position_size(balance, sl_pips)

        outcome = 0
        exit_price = entry_price
        exit_idx = idx

        for j in range(1, lookahead + 1):
            if idx + j >= len(df):
                break

            future_high = highs[idx + j]
            future_low = lows[idx + j]

            if signal == 1:
                tp_hit = future_high >= tp_price
                sl_hit = future_low <= sl_price

            else:
                tp_hit = future_low <= tp_price
                sl_hit = future_high >= sl_price

            if tp_hit and sl_hit:
                outcome = -1
                exit_price = sl_price
                exit_idx = idx + j
                break

            elif tp_hit:
                outcome = 1
                exit_price = tp_price
                exit_idx = idx + j
                break

            elif sl_hit:
                outcome = -1
                exit_price = sl_price
                exit_idx = idx + j
                break

        if outcome == 0:
            exit_price = closes[min(idx + lookahead, len(df) - 1)]

        if signal == 1:
            pnl_pips = exit_price - entry_price
        else:
            pnl_pips = entry_price - exit_price

        pnl_money = pip_distance_to_money(pnl_pips) * (lot_size / 0.01)

        balance += pnl_money

        equity_curve.append(balance)

        trades.append(
            {
                "entry_time": datetimes[idx],
                "exit_time": datetimes[exit_idx],
                "signal": signal,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "pnl_pips": pnl_pips,
                "pnl_money": pnl_money,
                "balance": balance,
                "outcome": outcome,
                "lot_size": lot_size,
            }
        )

    trades_df = pd.DataFrame(trades)

    return trades_df, equity_curve


def compute_statistics(trades_df: pd.DataFrame):
    if len(trades_df) == 0:
        return {}

    wins = trades_df[trades_df["pnl_money"] > 0]
    losses = trades_df[trades_df["pnl_money"] <= 0]

    gross_profit = wins["pnl_money"].sum()
    gross_loss = abs(losses["pnl_money"].sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = trades_df["balance"]

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max

    max_drawdown = drawdown.min()

    stats = {
        "total_trades": len(trades_df),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / len(trades_df),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "net_profit": trades_df["pnl_money"].sum(),
        "ending_balance": trades_df["balance"].iloc[-1],
        "max_drawdown_pct": max_drawdown * 100,
        "avg_win": wins["pnl_money"].mean() if len(wins) else 0,
        "avg_loss": losses["pnl_money"].mean() if len(losses) else 0,
        "avg_rr": abs(
            wins["pnl_money"].mean()
            / losses["pnl_money"].mean()
        ) if len(losses) else np.inf,
    }

    return stats


def print_statistics(stats: dict):
    print("\nBACKTEST RESULTS")
    print("=" * 60)

    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key:25s}: {value:.4f}")
        else:
            print(f"{key:25s}: {value}")


def save_outputs(
    trades_df: pd.DataFrame,
    stats: dict,
    config_path: str = "config/config.yaml",
):
    config = load_config(config_path)

    output_dir = Path(config["paths"]["logs"]) / "backtests"
    output_dir.mkdir(parents=True, exist_ok=True)

    trades_path = output_dir / "xgb_backtest_trades.csv"
    stats_path = output_dir / "xgb_backtest_stats.csv"

    trades_df.to_csv(trades_path, index=False)

    pd.DataFrame([stats]).to_csv(stats_path, index=False)

    print(f"\nSaved trades: {trades_path}")
    print(f"Saved stats : {stats_path}")


def main():
    df = load_signal_dataset()

    trades_df, equity_curve = run_backtest(
        df,
        lookahead=60,
    )

    stats = compute_statistics(trades_df)

    print_statistics(stats)

    save_outputs(
        trades_df,
        stats,
    )


if __name__ == "__main__":
    main()