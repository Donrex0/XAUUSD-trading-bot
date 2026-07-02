import threading
import time
import MetaTrader5 as mt5
import pandas as pd
import yaml

from live_ensemble_pipeline import run_once
from live_trade_manager import LiveTradeManager
from mt5_executor import MT5Executor


MAGIC = 202601


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_symbol():
    config = load_config()
    return config["project"]["symbol"]


def signal_loop(poll_seconds: int = 60):
    last_closed_candle = None

    while True:
        try:
            symbol = get_symbol()
            executor = MT5Executor()

            if not executor.connect():
                time.sleep(poll_seconds)
                continue

            if not mt5.symbol_select(symbol, True):
                print(f"Could not select symbol: {symbol}")
                executor.shutdown()
                time.sleep(poll_seconds)
                continue

            rates = mt5.copy_rates_from_pos(
                symbol,
                mt5.TIMEFRAME_M1,
                0,
                2,
            )

            executor.shutdown()

            if rates is None or len(rates) < 2:
                print(f"No M1 rates returned for {symbol}")
                time.sleep(poll_seconds)
                continue

            closed_candle_time = pd.to_datetime(
                rates[-2]["time"],
                unit="s",
            )

            if closed_candle_time != last_closed_candle and closed_candle_time.minute % 5 == 0:
            last_closed_candle = closed_candle_time

            print(f"\nNew closed candle: {closed_candle_time}")
            run_once()

            time.sleep(poll_seconds)

        except KeyboardInterrupt:
            print("Signal loop stopped.")
            break

        except Exception as e:
            print(f"Signal loop error: {e}")
            time.sleep(poll_seconds)


def main():
    symbol = get_symbol()

    executor = MT5Executor()

    if not executor.connect():
        return

    if not mt5.symbol_select(symbol, True):
        print(f"Could not select symbol: {symbol}")
        executor.shutdown()
        return

    executor.shutdown()

    trade_manager = LiveTradeManager(
        symbol=symbol,
        magic=MAGIC,
    )

    manager_thread = threading.Thread(
        target=trade_manager.loop,
        kwargs={"seconds": 5},
        daemon=True,
    )

    signal_thread = threading.Thread(
        target=signal_loop,
        kwargs={"poll_seconds": 60},
        daemon=True,
    )

    manager_thread.start()
    signal_thread.start()

    print(f"{symbol} XGBoost + LSTM ensemble bot is running continuously.")
    print("Trade manager active: breakeven, partial closes, trailing stop.")

    try:
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("Bot stopped by user.")


if __name__ == "__main__":
    main()