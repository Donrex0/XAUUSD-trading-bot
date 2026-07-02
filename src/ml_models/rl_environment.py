from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

from gymnasium import spaces


ACTION_HOLD = 0
ACTION_BUY = 1
ACTION_SELL = 2
ACTION_CLOSE = 3


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_columns():
    config = load_config()

    path = (
        Path(config["paths"]["processed_data"])
        / "ml"
        / "feature_columns.txt"
    )

    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f.readlines()]


def load_rl_dataset():
    config = load_config()

    path = (
        Path(config["paths"]["processed_data"])
        / "ensemble"
        / "xauusd_1m_ensemble.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)
    df = df.sort_values("datetime").reset_index(drop=True)

    return df


class XAUUSDTradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        window_size: int = 96,
        initial_balance: float = 50.0,
        spread_cost: float = 0.04,
        reward_scale: float = 100.0,
    ):
        super().__init__()

        self.df = df
        self.feature_cols = feature_cols

        self.window_size = window_size

        self.initial_balance = initial_balance
        self.spread_cost = spread_cost
        self.reward_scale = reward_scale

        self.action_space = spaces.Discrete(4)

        obs_shape = (
            window_size,
            len(feature_cols),
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs_shape,
            dtype=np.float32,
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = self.window_size

        self.balance = self.initial_balance
        self.equity = self.initial_balance

        self.position = 0

        self.entry_price = 0.0
        self.position_size = 0.01

        self.unrealized_pnl = 0.0

        self.trade_count = 0
        self.win_count = 0
        self.loss_count = 0

        self.max_balance = self.balance
        self.max_drawdown = 0.0

        self.total_reward = 0.0

        obs = self._get_observation()

        info = self._get_info()

        return obs, info

    def _get_observation(self):
        start = self.current_step - self.window_size
        end = self.current_step

        obs = self.df.iloc[start:end][self.feature_cols]

        obs = obs.astype(np.float32).to_numpy()

        mean = obs.mean(axis=0, keepdims=True)
        std = obs.std(axis=0, keepdims=True) + 1e-6

        obs = (obs - mean) / std

        return obs.astype(np.float32)

    def _current_price(self):
        return float(
            self.df.iloc[self.current_step]["close"]
        )

    def _update_unrealized(self):
        current_price = self._current_price()

        if self.position == 1:
            self.unrealized_pnl = (
                current_price - self.entry_price
            )

        elif self.position == -1:
            self.unrealized_pnl = (
                self.entry_price - current_price
            )

        else:
            self.unrealized_pnl = 0.0

    def _close_position(self):
        if self.position == 0:
            return 0.0

        pnl = self.unrealized_pnl - self.spread_cost

        self.balance += pnl

        self.trade_count += 1

        if pnl > 0:
            self.win_count += 1
        else:
            self.loss_count += 1

        self.position = 0
        self.entry_price = 0.0
        self.unrealized_pnl = 0.0

        self.max_balance = max(
            self.max_balance,
            self.balance,
        )

        dd = (
            self.balance - self.max_balance
        ) / self.max_balance

        self.max_drawdown = min(
            self.max_drawdown,
            dd,
        )

        return pnl

    def _open_position(self, direction):
        if self.position != 0:
            return

        self.position = direction
        self.entry_price = self._current_price()

    def _get_info(self):
        return {
            "balance": self.balance,
            "position": self.position,
            "entry_price": self.entry_price,
            "unrealized_pnl": self.unrealized_pnl,
            "trade_count": self.trade_count,
            "wins": self.win_count,
            "losses": self.loss_count,
            "drawdown": self.max_drawdown,
            "reward": self.total_reward,
        }

    def step(self, action):
        terminated = False
        truncated = False

        reward = 0.0

        self._update_unrealized()

        current_price = self._current_price()

        signal = int(
            self.df.iloc[self.current_step]["ensemble_signal"]
        )

        confidence = float(
            self.df.iloc[self.current_step].get(
                "ensemble_confidence",
                0.0,
            )
        )

        # HOLD
        if action == ACTION_HOLD:
            reward -= 0.001

            if self.position != 0:
                reward += self.unrealized_pnl * 0.02

        # BUY
        elif action == ACTION_BUY:
            if self.position == 0:
                self._open_position(1)

                if signal == 1:
                    reward += confidence * 0.2
                else:
                    reward -= 0.05

            elif self.position == -1:
                pnl = self._close_position()
                reward += pnl * self.reward_scale

                self._open_position(1)

        # SELL
        elif action == ACTION_SELL:
            if self.position == 0:
                self._open_position(-1)

                if signal == -1:
                    reward += confidence * 0.2
                else:
                    reward -= 0.05

            elif self.position == 1:
                pnl = self._close_position()
                reward += pnl * self.reward_scale

                self._open_position(-1)

        # CLOSE
        elif action == ACTION_CLOSE:
            pnl = self._close_position()

            reward += pnl * self.reward_scale

        self._update_unrealized()

        if self.position != 0:
            reward += self.unrealized_pnl * 0.01

        # penalize large drawdown
        if self.max_drawdown < -0.05:
            reward -= abs(self.max_drawdown) * 10

        # reward profitable equity growth
        equity_gain = (
            self.balance - self.initial_balance
        ) / self.initial_balance

        reward += equity_gain * 0.1

        self.total_reward += reward

        self.current_step += 1

        if self.current_step >= len(self.df) - 1:
            terminated = True

        obs = self._get_observation()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def render(self):
        print(
            f"Step={self.current_step} "
            f"Balance={self.balance:.2f} "
            f"Position={self.position} "
            f"PnL={self.unrealized_pnl:.4f}"
        )


if __name__ == "__main__":
    print("Loading RL dataset...")

    df = load_rl_dataset()

    feature_cols = load_feature_columns()

    env = XAUUSDTradingEnv(
        df=df,
        feature_cols=feature_cols,
    )

    obs, info = env.reset()

    print("\nRL Environment Test")
    print("=" * 60)

    print("Observation shape:", obs.shape)
    print("Info:", info)

    for _ in range(10):
        action = env.action_space.sample()

        obs, reward, done, trunc, info = env.step(action)

        print(
            f"Action={action} "
            f"Reward={reward:.4f} "
            f"Balance={info['balance']:.2f}"
        )