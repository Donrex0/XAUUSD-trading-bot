import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import MetaTrader5 as mt5


MAX_HOLD_MINUTES = 2
CLOSE_PROFIT_USD = 0.50
MAX_LOSS_USD = -2.00


@dataclass
class TradeState:
    ticket: int
    entry_price: float
    signal: int
    initial_sl: float
    tp1: float
    tp2: float
    tp3: float
    sl_distance: float
    volume: float
    open_time: datetime
    tp1_done: bool = False
    breakeven_done: bool = False
    tp2_done: bool = False
    trailing_active: bool = False


@dataclass
class LifecycleState:
    cooldown_until: datetime | None = None
    consecutive_losses: int = 0
    managed_trades: dict = field(default_factory=dict)


class LiveTradeManager:
    def __init__(self, symbol="XAUUSD", magic=202601):
        self.symbol = symbol
        self.magic = magic
        self.state = LifecycleState()

    def in_cooldown(self) -> bool:
        return self.state.cooldown_until is not None and datetime.utcnow() < self.state.cooldown_until

    def set_loss_cooldown(self, hours=4):
        self.state.cooldown_until = datetime.utcnow() + timedelta(hours=hours)

    def get_positions(self):
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return []
        return [p for p in positions if p.magic == self.magic]

    def close_partial(self, position, volume_to_close: float):
        if volume_to_close <= 0:
            return None

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None

        if position.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": round(volume_to_close, 2),
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 50,
            "magic": self.magic,
            "comment": "XAUUSD_AI_PARTIAL_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        return mt5.order_send(request)

    def close_position(self, position, reason="MANUAL_CLOSE"):
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None

        if position.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 50,
            "magic": self.magic,
            "comment": reason,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        print(f"Close request: ticket={position.ticket}, reason={reason}, profit={position.profit:.2f}, result={result}")

        return result

    def modify_sl_tp(self, position, new_sl: float, new_tp: float):
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": position.ticket,
            "symbol": self.symbol,
            "sl": new_sl,
            "tp": new_tp,
            "magic": self.magic,
            "comment": "XAUUSD_AI_SLTP_MANAGE",
        }
        return mt5.order_send(request)

    def register_new_trade(self, position, tp1, tp2, tp3, sl_distance, signal):
        self.state.managed_trades[position.ticket] = TradeState(
            ticket=position.ticket,
            entry_price=position.price_open,
            signal=signal,
            initial_sl=position.sl,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            sl_distance=sl_distance,
            volume=position.volume,
            open_time=datetime.fromtimestamp(position.time, tz=timezone.utc),
        )

    def auto_register_position(self, position):
        if position.ticket in self.state.managed_trades:
            return

        signal = 1 if position.type == mt5.POSITION_TYPE_BUY else -1

        if position.sl and position.sl > 0:
            sl_distance = abs(position.price_open - position.sl)
        else:
            sl_distance = 3.0

        if signal == 1:
            tp1 = position.price_open + sl_distance * 1.5
            tp2 = position.price_open + sl_distance * 2.5
            tp3 = position.price_open + sl_distance * 4.0
        else:
            tp1 = position.price_open - sl_distance * 1.5
            tp2 = position.price_open - sl_distance * 2.5
            tp3 = position.price_open - sl_distance * 4.0

        self.register_new_trade(
            position=position,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            sl_distance=sl_distance,
            signal=signal,
        )

        print(f"Auto-registered trade for management: {position.ticket}")

    def manage_position(self, position):
        self.auto_register_position(position)

        ticket = position.ticket
        state = self.state.managed_trades[ticket]

        open_time = datetime.fromtimestamp(position.time, tz=timezone.utc)
        now = datetime.now(timezone.utc)
        minutes_open = (now - open_time).total_seconds() / 60.0
        profit = float(position.profit)

        if profit >= CLOSE_PROFIT_USD:
            self.close_position(position, reason="AI_PROFIT_CLOSE")
            return

        if profit <= MAX_LOSS_USD:
            self.close_position(position, reason="AI_EMERGENCY_LOSS_CLOSE")
            return

        if minutes_open >= MAX_HOLD_MINUTES:
            self.close_position(position, reason="AI_TIME_CLOSE")
            return

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        current_price = tick.bid if state.signal == 1 else tick.ask

        if state.signal == 1:
            profit_distance = current_price - state.entry_price
            breakeven_sl = state.entry_price + 0.02
            tp1_hit = current_price >= state.tp1
            tp2_hit = current_price >= state.tp2
            trail_sl = current_price - (state.sl_distance * 1.5)
            better_sl = trail_sl > position.sl
        else:
            profit_distance = state.entry_price - current_price
            breakeven_sl = state.entry_price - 0.02
            tp1_hit = current_price <= state.tp1
            tp2_hit = current_price <= state.tp2
            trail_sl = current_price + (state.sl_distance * 1.5)
            better_sl = trail_sl < position.sl or position.sl == 0

        if not state.breakeven_done and profit_distance >= state.sl_distance * 0.5:
            self.modify_sl_tp(position, breakeven_sl, position.tp)
            state.breakeven_done = True
            print(f"Moved SL to breakeven for ticket {ticket}")

        if not state.tp1_done and tp1_hit:
            close_volume = max(round(position.volume * 0.30, 2), 0.01)
            if close_volume < position.volume:
                self.close_partial(position, close_volume)
            state.tp1_done = True
            print(f"TP1 partial close for ticket {ticket}")

        if not state.tp2_done and tp2_hit:
            close_volume = max(round(position.volume * 0.30, 2), 0.01)
            if close_volume < position.volume:
                self.close_partial(position, close_volume)
            state.tp2_done = True
            state.trailing_active = True
            print(f"TP2 partial close and trailing activated for ticket {ticket}")

        if state.trailing_active and better_sl:
            self.modify_sl_tp(position, trail_sl, position.tp)
            print(f"Trailing SL updated for ticket {ticket}")

    def manage_all_positions(self):
        positions = self.get_positions()

        active_tickets = {p.ticket for p in positions}

        for ticket in list(self.state.managed_trades.keys()):
            if ticket not in active_tickets:
                del self.state.managed_trades[ticket]

        for position in positions:
            self.manage_position(position)

    def loop(self, seconds=5):
        while True:
            self.manage_all_positions()
            time.sleep(seconds)