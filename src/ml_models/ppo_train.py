from pathlib import Path
import json

import numpy as np
import torch
import yaml

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import gymnasium as gym
import torch.nn as nn

from rl_environment import (
    load_rl_dataset,
    load_feature_columns,
    XAUUSDTradingEnv,
)


DEVICE = "cpu"

TOTAL_TIMESTEPS = 1_000_000

WINDOW_SIZE = 96


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TransformerFeatureExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        features_dim=256,
    ):
        super().__init__(
            observation_space,
            features_dim,
        )

        seq_len = observation_space.shape[0]
        input_dim = observation_space.shape[1]

        self.input_projection = nn.Linear(
            input_dim,
            128,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            batch_first=True,
            dropout=0.2,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
        )

        self.output = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, features_dim),
            nn.GELU(),
        )

    def forward(self, observations):
        x = self.input_projection(observations)

        x = self.transformer(x)

        x = x[:, -1, :]

        x = self.output(x)

        return x


def make_env(df, feature_cols):
    def _init():
        env = XAUUSDTradingEnv(
            df=df,
            feature_cols=feature_cols,
            window_size=WINDOW_SIZE,
        )

        env = Monitor(env)

        return env

    return _init


def split_dataset(df):
    train = df[df["datetime"] <= "2023-12-31 23:59:59"].copy()

    valid = df[
        (df["datetime"] > "2023-12-31 23:59:59")
        & (df["datetime"] <= "2024-12-31 23:59:59")
    ].copy()

    test = df[df["datetime"] > "2024-12-31 23:59:59"].copy()

    return train, valid, test


def train():
    print(f"Using device: {DEVICE}")

    df = load_rl_dataset()

    feature_cols = load_feature_columns()

    train_df, valid_df, test_df = split_dataset(df)

    print(f"Train rows: {len(train_df):,}")
    print(f"Valid rows: {len(valid_df):,}")
    print(f"Test rows: {len(test_df):,}")

    train_env = DummyVecEnv(
        [
            make_env(
                train_df,
                feature_cols,
            )
        ]
    )

    valid_env = DummyVecEnv(
        [
            make_env(
                valid_df,
                feature_cols,
            )
        ]
    )

    policy_kwargs = dict(
        features_extractor_class=TransformerFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=256,
        ),
        net_arch=dict(
            pi=[256, 128],
            vf=[256, 128],
        ),
    )

    model = PPO(
        "MlpPolicy",
        train_env,

        learning_rate=3e-4,

        n_steps=4096,
        batch_size=1024,

        n_epochs=10,

        gamma=0.995,
        gae_lambda=0.95,

        clip_range=0.2,

        ent_coef=0.005,
        vf_coef=0.5,

        max_grad_norm=1.0,

        tensorboard_log="./logs/ppo_tensorboard/",

        policy_kwargs=policy_kwargs,

        verbose=1,

        device=DEVICE,
    )

    eval_callback = EvalCallback(
        valid_env,

        best_model_save_path="./models/ppo_best/",

        log_path="./logs/ppo_eval/",

        eval_freq=50_000,

        deterministic=True,

        render=False,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=eval_callback,
        progress_bar=True,
    )

    save_outputs(model)


def save_outputs(model):
    config = load_config()

    models_dir = Path(config["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "ppo_agent.zip"

    model.save(str(model_path))

    print(f"\nSaved PPO agent: {model_path}")


if __name__ == "__main__":
    train()