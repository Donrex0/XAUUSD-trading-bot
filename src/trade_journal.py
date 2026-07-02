from pathlib import Path
from datetime import datetime
import csv
import yaml


ANALYSIS_COLUMNS = [
    "timestamp",
    "analysis_time",
    "symbol",
    "final_signal",
    "xgb_vote",
    "lstm_vote",
    "xgb_buy_prob",
    "xgb_sell_prob",
    "xgb_hold_prob",
    "lstm_buy_prob",
    "lstm_sell_prob",
    "lstm_hold_prob",
    "ensemble_confidence",
    "spread_pips",
    "filter_session",
    "filter_base_regime_ok",
    "filter_htf_regime_ok",
    "message",
]


TRADE_COLUMNS = [
    "timestamp",
    "symbol",
    "signal",
    "entry_price",
    "sl",
    "tp",
    "lot_size",
    "xgb_vote",
    "lstm_vote",
    "xgb_buy_prob",
    "xgb_sell_prob",
    "xgb_hold_prob",
    "lstm_buy_prob",
    "lstm_sell_prob",
    "lstm_hold_prob",
    "ensemble_confidence",
    "spread_pips",
    "ticket",
    "retcode",
    "broker_message",
]


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TradeJournal:
    def __init__(self, config_path="config/config.yaml"):
        config = load_config(config_path)

        base_dir = Path(config["paths"]["logs"]) / "trade_journal"
        base_dir.mkdir(parents=True, exist_ok=True)

        self.analysis_path = base_dir / "all_analysis_results.csv"
        self.trades_path = base_dir / "executed_trades.csv"

        self._ensure_file(self.analysis_path, ANALYSIS_COLUMNS)
        self._ensure_file(self.trades_path, TRADE_COLUMNS)

    def _ensure_file(self, path, columns):
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()

    def log_analysis(self, **kwargs):
        row = {col: "" for col in ANALYSIS_COLUMNS}
        row["timestamp"] = datetime.utcnow().isoformat()

        for key, value in kwargs.items():
            if key in row:
                row[key] = value

        with open(self.analysis_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ANALYSIS_COLUMNS)
            writer.writerow(row)

        print(f"Analysis saved → {self.analysis_path}")

    def log_trade(self, **kwargs):
        row = {col: "" for col in TRADE_COLUMNS}
        row["timestamp"] = datetime.utcnow().isoformat()

        for key, value in kwargs.items():
            if key in row:
                row[key] = value

        with open(self.trades_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TRADE_COLUMNS)
            writer.writerow(row)

        print(f"Trade saved → {self.trades_path}")