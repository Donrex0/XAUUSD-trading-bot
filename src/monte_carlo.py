from pathlib import Path

import numpy as np
import pandas as pd
import yaml


START_BALANCE = 50.0
N_SIMULATIONS = 1000
RANDOM_SEED = 42


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_test_trades(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)

    path = (
        Path(config["paths"]["logs"])
        / "backtests_v2"
        / "xgb_backtest_test_trades.csv"
    )

    if not path.exists():
        raise FileNotFoundError(f"Missing test trades file: {path}")

    df = pd.read_csv(path)
    print(f"Loaded test trades: {len(df):,}")

    return df


def calculate_max_drawdown(equity_curve: np.ndarray) -> float:
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max
    return drawdowns.min() * 100


def run_monte_carlo(
    pnl_values: np.ndarray,
    n_simulations: int = N_SIMULATIONS,
    start_balance: float = START_BALANCE,
) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    rows = []

    for sim in range(n_simulations):
        shuffled = rng.permutation(pnl_values)

        equity = start_balance + np.cumsum(shuffled)

        ending_balance = equity[-1]
        max_drawdown_pct = calculate_max_drawdown(equity)

        rows.append(
            {
                "simulation": sim + 1,
                "ending_balance": ending_balance,
                "net_profit": ending_balance - start_balance,
                "max_drawdown_pct": max_drawdown_pct,
                "min_balance": equity.min(),
            }
        )

    return pd.DataFrame(rows)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    percentiles = [5, 25, 50, 75, 95]

    rows = []

    for metric in [
        "ending_balance",
        "net_profit",
        "max_drawdown_pct",
        "min_balance",
    ]:
        values = results[metric].to_numpy()

        row = {"metric": metric}

        for p in percentiles:
            row[f"p{p}"] = np.percentile(values, p)

        row["mean"] = values.mean()
        row["std"] = values.std()

        rows.append(row)

    return pd.DataFrame(rows)


def print_summary(summary: pd.DataFrame) -> None:
    print("\nMONTE CARLO SUMMARY")
    print("=" * 70)
    print(summary)


def save_outputs(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)

    output_dir = Path(config["paths"]["logs"]) / "monte_carlo"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "monte_carlo_results.csv"
    summary_path = output_dir / "monte_carlo_summary.csv"

    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"\nSaved results: {results_path}")
    print(f"Saved summary: {summary_path}")


def main():
    trades = load_test_trades()

    if "pnl_money" not in trades.columns:
        raise ValueError("Trades file must contain pnl_money column.")

    pnl_values = trades["pnl_money"].to_numpy(dtype=float)

    results = run_monte_carlo(pnl_values)
    summary = summarize_results(results)

    print_summary(summary)
    save_outputs(results, summary)


if __name__ == "__main__":
    main()