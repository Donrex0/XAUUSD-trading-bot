import time
from dataclasses import dataclass
from typing import Optional

import MetaTrader5 as mt5


@dataclass
class MT5Config:
    symbol: str = "XAUUSDm"
    lot_size: float = 0.01
    deviation: int = 20
    magic_number: int = 202601
    max_spread_pips: float = 35.0


class MT5Executor:
    def __init__(self, config: Optional[MT5Config] = None):
        self.config = config or MT5Config()

    def connect(self) -> bool:
        if not mt5.initialize():
            print(f"MT5 initialize failed: {mt5.last_error()}")
            return False

        account = mt5.account_info()
        if account is None:
            print(f"MT5 account not found: {mt5.last_error()}")
            return False

        print(f"Connected to MT5 account: {account.login}")
        return True

    def shutdown(self) -> None:
        mt5.shutdown()
        print("MT5 shutdown complete.")

    def ensure_symbol(self) -> bool:
        symbol_info = mt5.symbol_info(self.config.symbol)

        if symbol_info is None:
            print(f"Symbol not found: {self.config.symbol}")
            return False

        if not symbol_info.visible:
            if not mt5.symbol_select(self.config.symbol, True):
                print(f"Failed to select symbol: {self.config.symbol}")
                return False

        return True

    def get_tick(self):
        tick = mt5.symbol_info_tick(self.config.symbol)

        if tick is None:
            print(f"No tick data for {self.config.symbol}")
            return None

        return tick

    def get_spread_pips(self) -> Optional[float]:
        tick = self.get_tick()

        if tick is None:
            return None

        spread = tick.ask - tick.bid

        # For XAUUSD, this project treats 0.01 price move as 1 pip.
        spread_pips = spread / 0.01

        return spread_pips

    def spread_ok(self) -> bool:
        spread = self.get_spread_pips()

        if spread is None:
            return False

        if spread > self.config.max_spread_pips:
            print(f"Spread too high: {spread:.2f} pips")
            return False

        return True

    def market_is_open(self) -> bool:
        tick = self.get_tick()

        if tick is None:
            return False

        now = int(time.time())

        # If tick is older than 60 seconds, market may be closed/frozen.
        if now - tick.time > 60:
            print("Market appears closed or tick is stale.")
            return False

        return True

    def get_open_positions(self):
        positions = mt5.positions_get(symbol=self.config.symbol)

        if positions is None:
            return []

        return list(positions)

    def has_open_position(self) -> bool:
        return len(self.get_open_positions()) > 0

    def send_market_order(
        self,
        signal: int,
        sl_price: float,
        tp_price: float,
        comment: str = "XAUUSD_AI_BOT",
    ):
        if signal not in [-1, 1]:
            print("Invalid signal. Use 1 for BUY or -1 for SELL.")
            return None

        if not self.ensure_symbol():
            return None

        if not self.market_is_open():
            return None

        if not self.spread_ok():
            return None

        if self.has_open_position():
            print("Existing position detected. Skipping new order.")
            return None

        tick = self.get_tick()

        if tick is None:
            return None

        if signal == 1:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.config.symbol,
            "volume": self.config.lot_size,
            "type": order_type,
            "price": price,
            "sl": sl_price,
            "tp": tp_price,
            "deviation": self.config.deviation,
            "magic": self.config.magic_number,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None:
            print(f"Order send failed: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Order rejected: retcode={result.retcode}, comment={result.comment}")
            return result

        print("Order executed successfully.")
        print(result)

        return result

    def modify_position_sl_tp(
        self,
        ticket: int,
        sl_price: float,
        tp_price: float,
    ):
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": self.config.symbol,
            "sl": sl_price,
            "tp": tp_price,
            "magic": self.config.magic_number,
            "comment": "XAUUSD_AI_BOT_SLTP_UPDATE",
        }

        result = mt5.order_send(request)

        if result is None:
            print(f"SL/TP modification failed: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"SL/TP modification rejected: {result.retcode}, {result.comment}")
            return result

        print(f"SL/TP modified for position {ticket}")
        return result


if __name__ == "__main__":
    executor = MT5Executor()

    if executor.connect():
        executor.ensure_symbol()
        print(f"Spread: {executor.get_spread_pips()} pips")
        print(f"Market open: {executor.market_is_open()}")
        print(f"Open positions: {executor.get_open_positions()}")
        executor.shutdown()