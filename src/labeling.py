from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_structure_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)
    structure_dir = Path(config["paths"]["processed_data"]) / "structure"

    data = {}

    for timeframe in config["files"].keys():
        path = structure_dir / f"xauusd_{timeframe}_structure.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing structure file: {path}")

        df = pd.read_parquet(path)
        data[timeframe] = df
        print(f"Loaded {timeframe}: {len(df):,} rows")

    return data


def label_trades(
    df: pd.DataFrame,
    lookahead: int = 60,
    atr_multiplier: float = 1.5,
    rr: float = 2.5,
) -> pd.DataFrame:
    """
    label:
       1  = BUY wins first
      -1  = SELL wins first
       0  = HOLD / no clean setup
    """

    out = df.copy()

    close = out["close"].to_numpy(dtype=np.float64)
    high = out["high"].to_numpy(dtype=np.float64)
    low = out["low"].to_numpy(dtype=np.float64)
    atr = out["atr_14"].to_numpy(dtype=np.float64)

    n = len(out)

    labels = np.zeros(n, dtype=np.int8)
    buy_hit_bars = np.full(n, -1, dtype=np.int32)
    sell_hit_bars = np.full(n, -1, dtype=np.int32)

    for i in range(n - lookahead):
        entry = close[i]
        r_value = atr[i] * atr_multiplier

        if not np.isfinite(r_value) or r_value <= 0:
            continue

        buy_tp = entry + (rr * r_value)
        buy_sl = entry - r_value

        sell_tp = entry - (rr * r_value)
        sell_sl = entry + r_value

        buy_result = 0
        sell_result = 0

        for j in range(1, lookahead + 1):
            idx = i + j

            # BUY path
            if buy_result == 0:
                buy_sl_hit = low[idx] <= buy_sl
                buy_tp_hit = high[idx] >= buy_tp

                if buy_sl_hit and buy_tp_hit:
                    buy_result = -1
                    buy_hit_bars[i] = j
                elif buy_tp_hit:
                    buy_result = 1
                    buy_hit_bars[i] = j
                elif buy_sl_hit:
                    buy_result = -1
                    buy_hit_bars[i] = j

            # SELL path
            if sell_result == 0:
                sell_sl_hit = high[idx] >= sell_sl
                sell_tp_hit = low[idx] <= sell_tp

                if sell_sl_hit and sell_tp_hit:
                    sell_result = -1
                    sell_hit_bars[i] = j
                elif sell_tp_hit:
                    sell_result = 1
                    sell_hit_bars[i] = j
                elif sell_sl_hit:
                    sell_result = -1
                    sell_hit_bars[i] = j

            if buy_result != 0 and sell_result != 0:
                break

        if buy_result == 1 and sell_result != 1:
            labels[i] = 1
        elif sell_result == 1 and buy_result != 1:
            labels[i] = -1
        else:
            labels[i] = 0

    out["label"] = labels
    out["buy_hit_bars"] = buy_hit_bars
    out["sell_hit_bars"] = sell_hit_bars
    out["label_lookahead"] = lookahead
    out["label_rr"] = rr
    out["label_atr_multiplier"] = atr_multiplier

    return out


def save_labeled_timeframes(
    data: Dict[str, pd.DataFrame],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    output_dir = Path(config["paths"]["processed_data"]) / "labeled"
    output_dir.mkdir(parents=True, exist_ok=True)

    for timeframe, df in data.items():
        output_path = output_dir / f"xauusd_{timeframe}_labeled.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved labeled {timeframe}: {output_path}")


def build_labels_for_all_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    data = load_structure_timeframes(config_path)

    labeled = {}

    for timeframe, df in data.items():
        print(f"\nLabeling {timeframe}...")

        if timeframe in ["1m", "5m", "15m"]:
            lookahead = 60
        elif timeframe in ["30m", "1h"]:
            lookahead = 48
        elif timeframe == "4h":
            lookahead = 30
        else:
            lookahead = 20

        out = label_trades(
            df=df,
            lookahead=lookahead,
            atr_multiplier=1.5,
            rr=2.5,
        )

        counts = out["label"].value_counts().sort_index()
        print(counts)

        labeled[timeframe] = out

    save_labeled_timeframes(labeled, config_path)
    return labeled


if __name__ == "__main__":
    build_labels_for_all_timeframes()