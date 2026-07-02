from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml


CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2

REGIME_TRENDING = 0
REGIME_RANGING = 1
REGIME_HIGH_VOLATILITY = 2
REGIME_CHOPPY = 3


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


def load_entry_dataset(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    path = Path(config["paths"]["processed_data"]) / "entry" / "xauusd_1m_entry.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Missing entry dataset: {path}")

    df = pd.read_parquet(path)
    print(f"Loaded entry dataset: {len(df):,} rows")
    return df


def add_xgboost_probabilities(
    df: pd.DataFrame,
    model,
    feature_cols: list[str],
    batch_size: int = 250_000,
) -> pd.DataFrame:
    out = df

    buy_probs = np.zeros(len(out), dtype=np.float32)
    sell_probs = np.zeros(len(out), dtype=np.float32)
    hold_probs = np.zeros(len(out), dtype=np.float32)

    total = len(out)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)

        print(f"Predicting probabilities {start:,} → {end:,}")

        X = out.iloc[start:end][feature_cols].astype(np.float32)
        probs = model.predict_proba(X)

        sell_probs[start:end] = probs[:, CLASS_SELL]
        hold_probs[start:end] = probs[:, CLASS_HOLD]
        buy_probs[start:end] = probs[:, CLASS_BUY]

    out["xgb_sell_prob"] = sell_probs
    out["xgb_hold_prob"] = hold_probs
    out["xgb_buy_prob"] = buy_probs

    out["xgb_direction"] = 0
    out.loc[
        (out["xgb_buy_prob"] > out["xgb_sell_prob"])
        & (out["xgb_buy_prob"] > out["xgb_hold_prob"]),
        "xgb_direction",
    ] = 1

    out.loc[
        (out["xgb_sell_prob"] > out["xgb_buy_prob"])
        & (out["xgb_sell_prob"] > out["xgb_hold_prob"]),
        "xgb_direction",
    ] = -1

    out["xgb_confidence"] = out[
        ["xgb_sell_prob", "xgb_hold_prob", "xgb_buy_prob"]
    ].max(axis=1)

    return out


def add_quality_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df

    out["session_quality_score"] = 0.0
    out.loc[
        (out["is_first_30m_london"] == 1) | (out["is_first_30m_ny"] == 1),
        "session_quality_score",
    ] = 1.0
    out.loc[
        (out["filter_session"] == 1) & (out["session_quality_score"] == 0.0),
        "session_quality_score",
    ] = 0.7

    out["regime_quality_score"] = 0.0
    out.loc[out["market_regime"] == REGIME_TRENDING, "regime_quality_score"] = 1.0
    out.loc[out["market_regime"] == REGIME_RANGING, "regime_quality_score"] = 0.7

    out["liquidity_sweep_score"] = (
        (out["sweep_reversal_bullish"] == 1)
        | (out["sweep_reversal_bearish"] == 1)
    ).astype(float)

    out["mtf_quality_score"] = (
        out["mtf_alignment_strength"] / 6.0
    ).clip(0, 1)

    return out


def add_signal_scores(
    df: pd.DataFrame,
    xgb_threshold: float = 0.70,
    final_threshold: float = 0.78,
) -> pd.DataFrame:
    out = df

    out["candidate_buy"] = (
        (out["xgb_buy_prob"] >= xgb_threshold)
        & (out["xgb_direction"] == 1)
        & (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1)
        & (out["filter_bullish_mtf"] == 1)
    ).astype(int)

    out["candidate_sell"] = (
        (out["xgb_sell_prob"] >= xgb_threshold)
        & (out["xgb_direction"] == -1)
        & (out["filter_session"] == 1)
        & (out["filter_base_regime_ok"] == 1)
        & (out["filter_htf_regime_ok"] == 1)
        & (out["filter_bearish_mtf"] == 1)
    ).astype(int)

    out["signal_score"] = (
        (out["xgb_confidence"] * 0.45)
        + (out["mtf_quality_score"] * 0.25)
        + (out["regime_quality_score"] * 0.15)
        + (out["session_quality_score"] * 0.10)
        + (out["liquidity_sweep_score"] * 0.05)
    )

    out["final_signal"] = 0

    out.loc[
        (out["candidate_buy"] == 1)
        & (out["signal_score"] >= final_threshold),
        "final_signal",
    ] = 1

    out.loc[
        (out["candidate_sell"] == 1)
        & (out["signal_score"] >= final_threshold),
        "final_signal",
    ] = -1

    out["signal_conflict"] = (
        (out["candidate_buy"] == 1) & (out["candidate_sell"] == 1)
    ).astype(int)

    out.loc[out["signal_conflict"] == 1, "final_signal"] = 0

    return out


def print_signal_report(df: pd.DataFrame) -> None:
    print("\nFinal signal counts:")
    print(df["final_signal"].value_counts().sort_index())

    signaled = df[df["final_signal"] != 0].copy()

    if len(signaled) == 0:
        print("\nNo final signals.")
        return

    print(f"\nTotal final signals: {len(signaled):,}")

    if "label" in signaled.columns:
        accuracy = (signaled["final_signal"] == signaled["label"]).mean()
        print(f"Final signal directional precision: {accuracy:.4f}")

        print("\nSignal breakdown:")
        print(
            signaled.groupby("final_signal")["label"]
            .value_counts()
            .rename("count")
        )

    print("\nSignal score summary:")
    print(signaled["signal_score"].describe())

    print("\nXGBoost confidence summary:")
    print(signaled["xgb_confidence"].describe())


def save_signal_dataset(df: pd.DataFrame, config_path: str = "config/config.yaml") -> None:
    config = load_config(config_path)

    output_dir = Path(config["paths"]["processed_data"]) / "signals"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xauusd_1m_signals.parquet"
    df.to_parquet(output_path, index=False)

    print(f"\nSaved signal dataset: {output_path}")


def main() -> None:
    df = load_entry_dataset()
    model = load_model()
    feature_cols = load_feature_columns()

    df = add_xgboost_probabilities(df, model, feature_cols)
    df = add_quality_scores(df)
    df = add_signal_scores(
        df,
        xgb_threshold=0.70,
        final_threshold=0.78,
    )

    print_signal_report(df)
    save_signal_dataset(df)


if __name__ == "__main__":
    main()