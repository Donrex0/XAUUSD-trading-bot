Here is the fully updated master prompt with the 65–75% win rate target baked into every layer:

---

# XAUUSD AI Trading Bot — Complete Master Prompt (Elite Edition)

## Project Overview

Build a complete, production-ready AI/ML-powered automated trading bot for the XAUUSD (Gold/USD) pair on MetaTrader 5 (MT5). This is an elite-tier bot targeting **65–75% win rate** with minimum 2:1 risk-reward ratio, achieved through extreme signal selectivity — the bot should take fewer trades but only the highest-probability setups. Designed to start on a $50 demo/live account at 0.01 lot size, with the long-term goal of passing a prop firm challenge (FTMO, The5ers, MyForexFunds).

**The key philosophy to achieve 65–75% win rate:** quality over quantity. The bot should reject 80–90% of potential signals. Only fire when all 8 layers fully align. Expect 3–8 trades per week maximum, not 20+. Every additional filter added reduces trade frequency but increases win rate — this is the intentional tradeoff.

---

## Data Available

XAUUSD historical data 2004–2025 across: 1min, 5min, 15min, 30min, 1H, 4H, 1D, 1W, 1M. Each dataset contains OHLCV only. All features must be engineered purely from OHLCV — no external data sources.

---

## Architecture — 8 Layers (build in this exact order)

### Layer 0 — Data Preprocessing & Feature Engineering

From raw OHLCV across all 9 timeframes, engineer the following per candle:

**Price action features:** log returns, percentage returns, candle body size, upper wick ratio, lower wick ratio, body-to-range ratio, higher-high flag, lower-low flag, inside bar flag, engulfing flag, pin bar flag, doji flag.

**Technical indicators per timeframe:** RSI(14), RSI(7), RSI slope (3-period), MACD line, MACD signal, MACD histogram, MACD histogram slope, ATR(14), ATR(7), ATR percentile rank (100-period), Bollinger Band upper/lower/width/percent-B, ADX(14), +DI, -DI, Stochastic %K, Stochastic %D, EMA(8), EMA(21), EMA(55), EMA(200), distance from each EMA as percentage, EMA ribbon alignment score (0–4, one point per aligned EMA pair), VWAP session-based, rolling 20-period volume mean, volume ratio, volume z-score.

**Multi-timeframe alignment:** for every candle on the base timeframe, compute individual trend direction on 1H, 4H, 1D (using EMA ribbon). MTF alignment score = number of timeframes agreeing with signal direction (0–3). Require score of 3/3 (full alignment) for 65–75% WR target — partial alignment is insufficient.

**Contextual features:** session flag, hour, day of week, minutes since session open, is-first-30-minutes-of-session flag (highest probability window).

**Structure features:** swing high/low (ZigZag with ATR-based threshold), distance to nearest swing, order block zone (high/low stored), FVG presence and distance, FVG age (candles since formed — prefer fresh FVGs under 10 candles old), BOS flag, CHoCH flag, number of unmitigated OBs above and below price.

**Premium/discount zone:** compute the range between most recent swing high and swing low. Price in upper 25% = premium (only sell from here). Price in lower 25% = discount (only buy from here). Price in middle 50% = equilibrium (avoid). This single filter eliminates a large percentage of low-probability trades.

**Trade labeling:** forward-looking labeling with fixed RR. Look forward up to 60 candles. BUY label = price hits +2.5R before -1R. LOSS label = price hits -1R before +2.5R. HOLD = neither triggered. Use ATR(14) × 1.5 as the R unit. The higher RR threshold (2.5R vs 2R) in labeling naturally selects only the strongest moves for training.

Save merged aligned feature dataframe as Parquet. Ensure zero lookahead bias in all feature computation.

---

### Layer 1 — Market Regime Detection

Train a Random Forest + XGBoost stacked classifier (two-model stack for higher regime accuracy) to label every candle: TRENDING (0), RANGING (1), HIGH_VOLATILITY (2), CHOPPY (3).

Add CHOPPY as a fourth regime specifically for the 65–75% WR target. Choppy markets are the primary source of false signals. A choppy regime is identified when: ADX < 25, ATR percentile < 40, price has crossed EMA(21) more than 4 times in the last 20 candles. All signals are hard-blocked in CHOPPY regime.

In TRENDING regime: only take trend-continuation setups (pullbacks to OB or FVG in trend direction). Never counter-trend trade.
In RANGING regime: only take mean-reversion setups at the extremes of the range (premium/discount zones). Maximum 1 trade per range cycle.
In HIGH_VOLATILITY regime: block all signals unless ensemble confidence exceeds 88%.
In CHOPPY regime: zero signals, no exceptions.

Regime must be confirmed on both the 1H and 4H simultaneously — not just one.

---

### Layer 2 — Multi-Timeframe Structure Analysis

Rule-based module computing the following every candle:

**Order block detection (strict rules for high WR):** an OB is only valid if: (1) it was followed by a displacement move of at least 3× ATR, (2) it has not been mitigated (price has not traded back through it), (3) it formed within the last 50 candles on 4H or last 20 candles on 1D, (4) it aligns with the higher-timeframe trend direction. Weak or old OBs are discarded.

**FVG detection:** only use FVGs that are: unmitigated, formed within 15 candles ago, in the direction of the higher-timeframe trend, size is at least 1× ATR (filter out micro-gaps that fill immediately).

**BOS/CHoCH:** require a confirmed closed candle beyond the swing level — not just a wick. A wick-only BOS is not counted.

**Liquidity sweep detection:** identify when price briefly spikes beyond a swing high/low (sweeping buy-side or sell-side liquidity) before reversing. A liquidity sweep followed by a strong reversal candle into an OB is the single highest-probability setup in this bot. Flag this pattern explicitly as SWEEP_REVERSAL — it gets a bonus weight in the ensemble.

**MTF confluence score:** 1 point each for: 1W trend aligned, 1D trend aligned, 4H trend aligned, price in premium/discount zone, valid unmitigated OB present, FVG present, liquidity sweep detected. Score 5/7 minimum required (was 3/5 before — raised for higher WR). SWEEP_REVERSAL pattern automatically contributes 2 points.

---

### Layer 3 — Precision Entry Timing

Applied on 15M, 5M, 1M only. ALL conditions must be met — no exceptions for 65–75% WR target:

**Session filter (strict):** signals only in the first 90 minutes of London session (07:00–08:30 GMT) and first 90 minutes of New York session (13:00–14:30 GMT). These are the statistically highest-probability windows for Gold. Outside these windows, all signals blocked regardless of quality.

**Entry candle requirements:** require a displacement/confirmation candle that closes convincingly in trade direction. The candle body must be at least 60% of the full candle range (no indecision candles). For buys: bullish engulfing, or pin bar with lower wick > 2× body, closing in upper third. For sells: bearish equivalents.

**RSI confirmation:** RSI(14) must not be overbought (>72) for buys or oversold (<28) for sells on the entry timeframe. Additionally, RSI must be trending in trade direction (RSI slope positive for buys).

**MACD confirmation:** MACD histogram must be positive and expanding for buys, negative and expanding for sells. No entry if MACD is contracting even if direction is correct.

**Volume confirmation:** entry candle volume must be above the 20-period rolling average (volume ratio > 1.2). Low-volume moves are traps. This filter alone significantly increases win rate.

**News blackout:** hard-block ±30 minutes around all high-impact USD and Gold events: NFP, CPI, PPI, FOMC, Fed Chair speech, US GDP, US Retail Sales, ISM Manufacturing, Gold-specific geopolitical shock events. Implement with economic calendar API or monthly-updated hardcoded schedule.

**Maximum spread filter:** if live spread exceeds 4 pips at signal time, block the trade. Wide spreads destroy edge on tight setups.

**Minimum signal gap:** do not take two signals within 4 hours of each other in the same direction. Prevents overtrading on the same move.

---

### Layer 4 — ML/AI Signal Generation (Ensemble of 4 models)

All models trained with walk-forward validation only. For 65–75% WR, the models must be tuned for precision over recall — it is better to miss a winner than to take a loser.

**Model 1 — XGBoost (precision-optimised):**
- Input: all engineered features
- Target: BUY(1) / LOSS(0) / HOLD(2)
- Optimise for precision on BUY class, not overall accuracy. Use `scale_pos_weight` to handle class imbalance.
- Hyperparameter tune with Optuna, 150 trials, optimising F1-precision on validation set
- Use SHAP values — keep only top 30 features by importance, drop the rest (reduces noise)
- Threshold: only signal BUY if P(BUY) > 0.70 (raised from 0.65 for higher WR)
- Output: probability score + top 5 SHAP features driving the prediction

**Model 2 — LSTM (PyTorch, precision-tuned):**
- Input: last 80 candles × top 30 features, stacked across 1M, 15M, 1H timeframes
- Architecture: 3 LSTM layers (256, 128, 64 hidden units), dropout 0.4, batch normalisation, dense output
- Use focal loss instead of cross-entropy (focal loss penalises easy negatives less, improving precision on hard positives)
- Output: BUY/SELL/HOLD + confidence
- Only counts as a BUY vote if confidence > 0.72

**Model 3 — Transformer with cross-timeframe attention:**
- Input: multi-timeframe sequences with learnable positional encoding
- Cross-attention layers between 1M, 15M, 1H, 4H feature sequences
- The attention mechanism learns which timeframe relationships matter most for Gold
- Output: direction + attention weights (use these to explain which TF drove the signal)
- Only counts as a BUY vote if confidence > 0.72

**Model 4 — PPO Reinforcement Learning agent:**
- Custom Gym environment: XAUUSD market simulation with realistic spread and slippage
- State: last 80 candles of top features + current position + unrealised P&L + session + regime
- Actions: BUY, SELL, HOLD, CLOSE_LONG, CLOSE_SHORT
- Reward: +2.5 for hitting TP2, +1.0 for hitting TP1, -1.0 for hitting SL, -0.1 per candle held (time penalty to avoid overholding), -2.0 for trading in choppy/high-vol regime
- Train 1,000,000 timesteps minimum
- Only counts as a BUY vote if value estimate for BUY action > HOLD action by a margin of 0.3

**Ensemble voting rule for 65–75% WR:** signal fires ONLY when ALL 4 models agree (4/4 consensus, not 3/4). This is the single most impactful change for hitting 65–75% WR. When 3/4 agree, log the signal as a near-miss for analysis but do not execute. When 4/4 agree, proceed to Layer 5.

Model weights updated weekly. Any model with rolling 20-trade accuracy below 50% has its vote suspended until accuracy recovers above 55%.

---

### Layer 5 — Signal Fusion & Confidence Scoring

Compute final SIGNAL_SCORE only after 4/4 ensemble consensus:

```
SIGNAL_SCORE =
  (ensemble avg confidence × 0.35)
+ (MTF confluence score/7 × 0.25)
+ (regime quality score × 0.20)    ← 1.0 for TRENDING, 0.7 for RANGING, 0.0 for others
+ (session quality score × 0.10)   ← 1.0 for first 30min, 0.7 for 30–90min
+ (liquidity sweep bonus × 0.10)   ← 1.0 if SWEEP_REVERSAL flagged, 0.0 otherwise
```

Minimum SIGNAL_SCORE to execute: **0.78** (raised from 0.72 — this threshold is the precision gate).

Additional quality checks before execution:
- Confirm price is still within the OB/FVG zone at time of execution (not already moved away)
- Confirm spread is still within limits at time of execution
- Confirm no open trade is already running in the same direction
- Confirm daily loss limit not breached

Log every evaluated signal with all component scores regardless of outcome. This data is gold for future model improvement.

Cooldown rule: after any SL hit, mandatory 1 full session cooldown before next trade. After 2 consecutive SL hits, mandatory 24-hour cooldown.

---

### Layer 6 — Dynamic Risk Management & SL Shifting

Runs on every tick for all open positions.

**Initial SL placement:** 3 pips beyond the nearest valid order block boundary, plus ATR(14) × 0.5 buffer. Hard minimum 25 pips on XAUUSD (never tighter — Gold noise will stop you out). Hard maximum 80 pips — if the setup requires a wider SL the RR is no longer valid, skip the trade.

**TP levels:**
- TP1 = entry + (SL distance × 1.5) — partial close target
- TP2 = entry + (SL distance × 2.5) — main target
- TP3 = entry + (SL distance × 4.0) or next major HTF structure, whichever is closer

**Stage 1 — Entry to +0.5R:** SL at initial placement. No adjustment. Hold steady.

**Stage 2 — At +0.5R move:** shift SL to breakeven + 2 pips (covers spread). Trade is now zero-risk. Close 20% of position to bank partial profit.

**Stage 3 — At +1R hit:** close 30% of position. Move SL to +0.3R (guaranteed profit locked). Begin 25-pip fixed trailing step.

**Stage 4 — At +2.5R hit (TP2):** close 30% of position. Switch to ATR(14) × 1.5 dynamic trailing stop. Let remaining 20% run for potential TP3 (4R).

**Stage 5 — Extended move beyond +4R:** tighten trail to ATR(14) × 1.0. This captures exceptional trending days on Gold where 500+ pip moves occur.

**Position split summary:** at entry = 100%. At +0.5R close 20% → 80% remains. At +1R close 30% → 50% remains. At TP2 close 30% → 20% rides with trail. This structure guarantees profit on any trade that reaches +1R.

**Account-level hard limits:**
- Max risk per trade: 3% of current balance
- Max simultaneous trades: 2
- Max daily loss: 5% → full pause until next day
- Max weekly loss: 10% → pause + manual review required
- Max consecutive SL hits: 3 → 24-hour pause + alert
- Lot size: 0.01 fixed throughout demo and $50 live phase
- Never increase lot size on a losing streak (no martingale, ever)

---

### Layer 7 — MT5 Execution Engine

**Connection:** initialise MT5, authenticate, select XAUUSD, verify spread ≤ 4 pips, verify market open, verify sufficient margin for 0.01 lot. If any check fails, log and abort — never send orders without all checks passing.

**Order execution:** `mt5.order_send()` with ORDER_TYPE_BUY/SELL. Always embed SL and TP directly on the order as safety fallback. Market execution only. Verify order return code — if not TRADE_RETCODE_DONE, retry once after 2 seconds, then alert and abort.

**Tick loop (separate thread, every 500ms):** check all open positions, apply Stage 1–5 SL logic, modify SL/TP via TRADE_ACTION_SLTP when stage thresholds are crossed.

**Signal loop (on every closed 1M candle):** pull latest OHLCV → compute features → run regime check → run structure analysis → run Layer 3 filters → run 4 ML models → ensemble vote → signal fusion score → if score ≥ 0.78, run risk checks → execute.

**Error handling:** every MT5 call wrapped in try/except. Connection loss → 3 retries at 5-second intervals → pause bot → Telegram/email alert. Order rejection → log error code → do not retry automatically → alert for manual review.

**Alerts:** implement Telegram bot alerts for: new trade opened, SL hit, TP hit, daily limit breached, bot paused, connection lost, model accuracy degraded.

**Logging:** every signal (fired and blocked), every order, every SL modification, every partial close, every trade close — logged to SQLite and CSV with: timestamp, signal_score, all 4 model votes and confidences, SHAP top features, MTF score, regime, session, entry, SL, TP1/2/3, lot, outcome, pips, RR achieved, partial close details.

---

## Backtesting & Validation Framework

Use vectorbt for backtesting (fastest for 1M tick-level data).

**Walk-forward splits:**
- Train: January 2004 – July 2024
- Validation: August 2024 – October 2024
- Test (untouched until final): November 2024 – May 2025

**Required targets on unseen test set to proceed to demo:**

| Metric | Minimum to proceed | Elite target |
|--------|-------------------|--------------|
| Win rate | 65% | 70–75% |
| Profit factor | 2.0 | 2.5+ |
| Max drawdown | < 12% | < 8% |
| Sharpe ratio | > 1.8 | > 2.2 |
| Expectancy | > +0.9R/trade | > +1.2R/trade |
| Total trades (test period) | > 60 | — |
| Avg trades per week | 3–8 | 4–6 |

If win rate is below 65% on test set, do not proceed. Increase SIGNAL_SCORE threshold, tighten MTF confluence requirement, or retrain models with more conservative precision tuning.

**Monte Carlo:** 1,000 shuffles of trade sequence. Bot must survive (account not blown) at the 5th percentile worst case. Report 5th/25th/50th/75th/95th percentile equity curves.

**Realistic backtest costs per trade:** 3-pip spread + 1-pip slippage entry + 1-pip slippage exit + overnight swap where applicable.

---

## Technology Stack

```
Python:        3.11+
Data:          pandas, numpy, pandas-ta, ta-lib
ML:            scikit-learn, xgboost, lightgbm, pytorch, pytorch-forecasting
RL:            stable-baselines3, gymnasium
Backtesting:   vectorbt
Optimisation:  optuna
MT5:           MetaTrader5
Logging:       mlflow, sqlite3, csv
Scheduling:    APScheduler
Alerts:        python-telegram-bot
Explainability:shap
```

---

## Project File Structure

```
xauusd_bot/
├── data/
│   ├── raw/                  ← original OHLCV CSVs per timeframe
│   ├── processed/            ← merged aligned feature parquet files
│   └── labels/               ← trade labels per timeframe
├── models/
│   ├── regime_stack.pkl      ← RF + XGB stacked regime classifier
│   ├── xgboost_signal.pkl
│   ├── lstm_signal.pt
│   ├── transformer_signal.pt
│   └── rl_agent.zip
├── src/
│   ├── feature_engineering.py
│   ├── regime_detector.py
│   ├── structure_analysis.py
│   ├── entry_filter.py
│   ├── ml_models/
│   │   ├── xgboost_model.py
│   │   ├── lstm_model.py
│   │   ├── transformer_model.py
│   │   └── rl_agent.py
│   ├── ensemble.py
│   ├── signal_fusion.py
│   ├── risk_manager.py
│   ├── mt5_executor.py
│   ├── backtester.py
│   ├── monte_carlo.py
│   └── logger.py
├── config/
│   └── config.yaml
├── logs/
│   ├── trades.csv
│   ├── signals.csv
│   └── trades.db
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_backtest_results.ipynb
│   └── 05_monte_carlo.ipynb
├── tests/
├── alerts/
│   └── telegram_alerts.py
├── main.py
└── requirements.txt
```

---

## Build Order (strict)

1. `feature_engineering.py`
2. `regime_detector.py`
3. `structure_analysis.py`
4. `backtester.py` skeleton (needed to validate each layer as it's built)
5. `xgboost_model.py` — validate alone first, must hit 60%+ precision on validation
6. `lstm_model.py`
7. `transformer_model.py`
8. `rl_agent.py`
9. `ensemble.py` — 4/4 consensus logic
10. `entry_filter.py`
11. `signal_fusion.py` — SIGNAL_SCORE ≥ 0.78
12. `risk_manager.py` — all 5 SL stages + account limits
13. `mt5_executor.py`
14. `telegram_alerts.py`
15. `monte_carlo.py`
16. `main.py` — full bot loop

---

## Account & Trading Parameters

```yaml
account_balance_start:   50.00
currency:                USD
lot_size:                0.01
instrument:              XAUUSD
max_risk_per_trade_pct:  3.0
min_sl_pips:             25
max_sl_pips:             80
min_rr_ratio:            2.0
target_rr_tp1:           1.5
target_rr_tp2:           2.5
target_rr_tp3:           4.0
max_open_trades:         2
daily_loss_limit_pct:    5.0
weekly_loss_limit_pct:   10.0
max_consecutive_losses:  3
signal_score_threshold:  0.78
ensemble_consensus:      4            # all 4 models must agree
mtf_confluence_min:      5            # out of 7 points
model_confidence_min:    0.72
session_london_start:    "07:00"
session_london_end:      "08:30"
session_ny_start:        "13:00"
session_ny_end:          "14:30"
news_blackout_mins:      30
max_spread_pips:         4
min_volume_ratio:        1.2
cooldown_after_loss_hrs: 4
cooldown_after_2_losses: 24
retrain_frequency_weeks: 4
```

---

## Phased Deployment Plan

| Phase | Duration | Goal |
|-------|----------|------|
| 0 — Build & backtest | Weeks 1–16 | Hit all performance targets on unseen test data |
| 1 — Demo trading | Weeks 17–24 | 50+ trades, 3 consecutive profitable weeks, WR ≥ 65% |
| 2 — $50 live | Weeks 25–30 | Execution validation only, confirm live ≈ demo |
| 3 — Scale $200–$500 | After demo proof | Proper SL sizing, compounding begins |
| 4 — Prop firm challenge | After 3-month track record | FTMO $10k challenge, bot runs it automatically |

---

## Non-Negotiable Rules

- 4/4 ensemble consensus required — never lower this to 3/4 to increase trade frequency
- Never trade below 2:1 RR regardless of signal strength
- Never trade in CHOPPY or HIGH_VOLATILITY regimes
- Never trade outside London or New York session windows
- Never disable news blackout
- Never use martingale or increase lot size after losses
- Walk-forward validation only — zero lookahead bias
- Always include spread, slippage, and swap in backtests
- Retrain all models every 4 weeks
- The $50 live account is a debugging tool only — never judge strategy performance on it
- Minimum 60 trades required in test set before evaluating win rate (statistical significance)

---

