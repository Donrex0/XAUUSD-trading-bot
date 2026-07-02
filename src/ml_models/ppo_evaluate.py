from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stable_baselines3 import PPO

from rl_environment import (
    XAUUSDTradingEnv,
    load_feature_columns,
    load_rl_dataset,
)


START_BALANCE = 50.0


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_dataset(df):
    train = df[df["datetime"] <= "2023-12-31 23:59:59"].copy()

    valid = df[
        (df["datetime"] > "2023-12-31 23:59:59")
        & (df["datetime"] <= "2024-12-31 23:59:59")
    ].copy()

    test = df[df["datetime"] > "2024-12-31 23:59:59"].copy()

    return train, valid, test


def calculate_max_drawdown(equity):
    equity = np.array(equity, dtype=float)

    if len(equity) == 0:
        return 0.0

    running_max = np.maximum.accumulate(equity)
    drawdown = (equity - running_max) / running_max

    return drawdown.min() * 100


def evaluate_agent(model, df, feature_cols, period_name):
    env = XAUUSDTradingEnv(
        df=df.reset_index(drop=True),
        feature_cols=feature_cols,
        window_size=96,
    )

    obs, info = env.reset()

    done = False
    truncated = False

    actions = []
    rewards = []
    balances = []
    positions = []

    step_count = 0

    while not done and not truncated:
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = int(action)

        obs, reward, done, truncated, info = env.step(action)

        actions.append(action)
        rewards.append(reward)
        balances.append(info["balance"])
        positions.append(info["position"])

        step_count += 1

        if step_count % 100_000 == 0:
            print(f"{period_name}: evaluated {step_count:,} steps")

    action_counts = pd.Series(actions).value_counts().sort_index()

    final_balance = balances[-1] if balances else START_BALANCE

    total_trades = info["trade_count"]
    wins = info["wins"]
    losses = info["losses"]

    win_rate = wins / total_trades if total_trades > 0 else 0.0

    net_profit = final_balance - START_BALANCE

    max_dd = calculate_max_drawdown(balances)

    avg_reward = float(np.mean(rewards)) if rewards else 0.0

    stats = {
        "period": period_name,
        "steps": step_count,
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "starting_balance": START_BALANCE,
        "ending_balance": final_balance,
        "net_profit": net_profit,
        "max_drawdown_pct": max_dd,
        "avg_reward": avg_reward,
        "total_reward": float(np.sum(rewards)) if rewards else 0.0,
        "action_hold": int(action_counts.get(0, 0)),
        "action_buy": int(action_counts.get(1, 0)),
        "action_sell": int(action_counts.get(2, 0)),
        "action_close": int(action_counts.get(3, 0)),
    }

    return stats


def save_results(results):
    config = load_config()

    out_dir = Path(config["paths"]["logs"]) / "ppo_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "ppo_evaluation_results.csv"

    pd.DataFrame(results).to_csv(path, index=False)

    print(f"\nSaved PPO evaluation: {path}")


def main():
    config = load_config()

    model_path = Path(config["paths"]["models"]) / "ppo_agent.zip"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    print(f"Loading PPO model: {model_path}")

    model = PPO.load(str(model_path), device="cpu")

    df = load_rl_dataset()
    feature_cols = load_feature_columns()

    train_df, valid_df, test_df = split_dataset(df)

    results = []

    for period_name, period_df in [
        ("valid", valid_df),
        ("test", test_df),
    ]:
        print(f"\nEvaluating PPO on {period_name}...")
        stats = evaluate_agent(
            model=model,
            df=period_df,
            feature_cols=feature_cols,
            period_name=period_name,
        )

        print("\nPPO Evaluation Result")
        print("=" * 60)

        for k, v in stats.items():
            if isinstance(v, float):
                print(f"{k:25s}: {v:.6f}")
            else:
                print(f"{k:25s}: {v}")

        results.append(stats)

    save_results(results)


if __name__ == "__main__":
    main()