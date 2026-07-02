from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RiskConfig:
    fixed_lot_size: float = 0.01

    sl_atr_multiplier: float = 1.5
    rr_tp1: float = 1.5
    rr_tp2: float = 2.5
    rr_tp3: float = 4.0


@dataclass
class TradeLevels:
    entry: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    sl_distance: float
    risk_amount: float
    position_size: float


class RiskManager:
    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()

    def compute_trade_levels(
        self,
        signal: int,
        entry_price: float,
        atr_value: float,
    ) -> Optional[TradeLevels]:

        if signal not in [-1, 1]:
            return None

        if not np.isfinite(atr_value) or atr_value <= 0:
            atr_value = 1.0

        entry = float(entry_price)

        sl_distance = float(atr_value) * self.config.sl_atr_multiplier

        if signal == 1:
            stop_loss = entry - sl_distance
            tp1 = entry + (sl_distance * self.config.rr_tp1)
            tp2 = entry + (sl_distance * self.config.rr_tp2)
            tp3 = entry + (sl_distance * self.config.rr_tp3)

        else:
            stop_loss = entry + sl_distance
            tp1 = entry - (sl_distance * self.config.rr_tp1)
            tp2 = entry - (sl_distance * self.config.rr_tp2)
            tp3 = entry - (sl_distance * self.config.rr_tp3)

        return TradeLevels(
            entry=entry,
            stop_loss=stop_loss,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            sl_distance=sl_distance,
            risk_amount=0.0,
            position_size=self.config.fixed_lot_size,
        )

    def can_trade(self) -> bool:
        return True

    def register_trade_result(self, pnl_pct: float) -> None:
        pass

    def reset_daily(self) -> None:
        pass

    def reset_weekly(self) -> None:
        pass


if __name__ == "__main__":
    rm = RiskManager()

    trade = rm.compute_trade_levels(
        signal=1,
        entry_price=2500.0,
        atr_value=30.0,
    )

    print("\nRisk Manager Test")
    print("=" * 50)
    print(trade)