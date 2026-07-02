from pathlib import Path
from typing import Dict

import pandas as pd
import yaml


REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{timeframe}: missing columns {missing}")

    df = df[REQUIRED_COLUMNS].copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%Y.%m.%d %H:%M",
        errors="coerce",
    )

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    df = df.drop_duplicates(subset=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    invalid = (
        (df["High"] < df["Low"])
        | (df["Open"] <= 0)
        | (df["High"] <= 0)
        | (df["Low"] <= 0)
        | (df["Close"] <= 0)
        | (df["Volume"] < 0)
    )

    if invalid.any():
        raise ValueError(f"{timeframe}: invalid OHLCV rows found: {invalid.sum()}")

    df = df.rename(
        columns={
            "Date": "datetime",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    df["timeframe"] = timeframe
    return df


def load_single_csv(file_path: Path, timeframe: str) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file for {timeframe}: {file_path}")

    df = pd.read_csv(file_path, sep=";")
    return clean_ohlcv(df, timeframe)


def load_all_timeframes(config_path: str = "config/config.yaml") -> Dict[str, pd.DataFrame]:
    config = load_config(config_path)

    raw_dir = Path(config["paths"]["raw_data"])
    files = config["files"]

    data = {}

    for timeframe, filename in files.items():
        file_path = raw_dir / filename
        df = load_single_csv(file_path, timeframe)
        data[timeframe] = df

        print(
            f"{timeframe:>3} loaded | "
            f"rows={len(df):,} | "
            f"from={df['datetime'].min()} | "
            f"to={df['datetime'].max()}"
        )

    return data


def save_to_parquet(
    data: Dict[str, pd.DataFrame],
    config_path: str = "config/config.yaml",
) -> None:
    config = load_config(config_path)
    processed_dir = Path(config["paths"]["processed_data"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    for timeframe, df in data.items():
        output_path = processed_dir / f"xauusd_{timeframe}.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved {timeframe} → {output_path}")


if __name__ == "__main__":
    all_data = load_all_timeframes()
    save_to_parquet(all_data)