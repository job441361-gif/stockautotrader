#!/usr/bin/env python3
"""
AutoTrader — Online learning paper-trading agent (immediate learning + trading)

Drop-in path: ~/pctradescan-app/autotrader/autotrader.py

PHASE B upgrades in this version:
- Fix "constant drain": default COMMISSION=0.0 and SLIPPAGE_BPS=0.0 (override via .env if desired)
- Add trade-quality filters: min price, min liquidity, min bars, avoid illiquid churn
- More model context: 12 features (multi-horizon returns, ATR/range, vol spike, VWAP dev, SPY regime)
- Confidence gating: skip weak predictions close to 0.5
- Optional epsilon decay over time (AUTOTRADER_EPSILON_DECAY)
- Safe model migration: old model.npz will reinit if shape mismatch (no crash)

Note: This is still a toy paper-trader. It is not financial advice.
"""

import os
import time
import json
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone, date
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import requests
import logging

import yfinance as yf
from dotenv import dotenv_values

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# -------------------- Logging --------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("autotrader")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# -------------------- Config & paths --------------------
ROOT = os.path.expanduser("~/pctradescan-app")
AUTOTRADER_DIR = os.path.join(ROOT, "autotrader")
os.makedirs(AUTOTRADER_DIR, exist_ok=True)

CFG = dotenv_values(os.path.join(ROOT, ".env"))

def _f(key: str, default: float) -> float:
    try:
        return float(CFG.get(key, default))
    except Exception:
        return float(default)

def _i(key: str, default: int) -> int:
    try:
        return int(CFG.get(key, default))
    except Exception:
        return int(default)

def _s(key: str, default: str) -> str:
    v = CFG.get(key, default)
    return (v if v is not None else default).strip()

STARTING_CASH = _f("AUTOTRADER_STARTING_CASH", 1500.0)

CMD_PORT = _i("AUTOTRADER_COMMAND_PORT", 9999)
WEBHOOK_PORT = _i("AUTOTRADER_WEBHOOK_PORT", 8090)
DISCORD_WEBHOOK = _s("AUTOTRADER_DISCORD_WEBHOOK", "")

FINNHUB_API_KEY = _s("FINNHUB_API_KEY", _s("AUTOTRADER_FINNHUB_API_KEY", ""))

# Scanner params
SCAN_INTERVAL = _i("AUTOTRADER_SCAN_INTERVAL", 60)  # seconds between scan cycles
BAR_INTERVAL = _s("AUTOTRADER_BAR_INTERVAL", "1m")
BAR_LOOKBACK_DAYS = _i("AUTOTRADER_BAR_LOOKBACK", 5)  # used for non-intraday
MAX_TICKERS_PER_SCAN = _i("AUTOTRADER_MAX_TICKERS_PER_SCAN", 60)

# Throttle/backoff
YF_BACKOFF_SECONDS = _i("AUTOTRADER_YF_BACKOFF_SECONDS", 15)
CACHE_TTL_SECONDS = _i("AUTOTRADER_CACHE_TTL_SECONDS", 55)

HEARTBEAT_EVERY_N_SCANS = _i("AUTOTRADER_HEARTBEAT_EVERY_N_SCANS", 20)

# Learning hyperparams
EPSILON = _f("AUTOTRADER_EPSILON", 0.35)
EPSILON_DECAY = _f("AUTOTRADER_EPSILON_DECAY", 0.0)  # 0 disables; otherwise epsilon *= exp(-decay * scans)
LEARNING_RATE = _f("AUTOTRADER_LR", 0.02)
L2 = _f("AUTOTRADER_L2", 1e-4)

# Signal gating
MIN_EDGE = _f("AUTOTRADER_MIN_EDGE", 0.02)      # require |p - 0.5| >= MIN_EDGE to act
MIN_PROB_LONG = _f("AUTOTRADER_MIN_PROB_LONG", 0.55)
MAX_PROB_SHORT = _f("AUTOTRADER_MAX_PROB_SHORT", 0.45)

# Trade-quality filters (defaults allow sub-$1 but block ultra-illiquid churn)
MIN_PRICE = _f("AUTOTRADER_MIN_PRICE", 0.50)
MAX_PRICE = _f("AUTOTRADER_MAX_PRICE", 2000.0)
MIN_BARS = _i("AUTOTRADER_MIN_BARS", 60)  # minimum bars needed for features
LIQ_WINDOW_BARS = _i("AUTOTRADER_LIQ_WINDOW_BARS", 30)
MIN_DOLLAR_VOL = _f("AUTOTRADER_MIN_DOLLAR_VOL", 250000.0)  # approx over LIQ_WINDOW_BARS
MIN_AVG_VOL = _f("AUTOTRADER_MIN_AVG_VOL", 1000.0)          # avg bar volume over LIQ_WINDOW_BARS

# Position/risk
MAX_OPEN_POS = _i("AUTOTRADER_MAX_OPEN_POS", 5)
MAX_POS_FRAC = _f("AUTOTRADER_MAX_POS_FRAC", 0.20)  # cap per-position exposure vs equity
TARGET_POS_FRAC = _f("AUTOTRADER_TARGET_POS_FRAC", 0.08)  # typical target sizing

# IMPORTANT: defaults changed to remove guaranteed churn costs; override in .env if desired
COMMISSION = _f("AUTOTRADER_COMMISSION", 0.0)
SLIPPAGE_BPS = _f("AUTOTRADER_SLIPPAGE_BPS", 0.0)

STOP_LOSS_PCT = _f("AUTOTRADER_STOP_LOSS_PCT", 0.03)
TAKE_PROFIT_PCT = _f("AUTOTRADER_TAKE_PROFIT_PCT", 0.06)

DAILY_MAX_DD = _f("AUTOTRADER_DAILY_MAX_DD", 0.03)         # fraction, e.g. 0.03 = 3%
DAILY_MAX_RISK = _f("AUTOTRADER_DAILY_MAX_RISK", 0.05)     # fraction of day-start equity

MAX_TRADES_PER_TICKER = _i("AUTOTRADER_MAX_TRADES_PER_TICKER", 3)

# Time/market window (ET)
EXTENDED_HOURS = _i("AUTOTRADER_EXTENDED_HOURS", 1)  # 1 = trade 4:00–20:00 ET, 0 = 9:30–16:00 ET
MAX_HOLD_MINUTES = _i("AUTOTRADER_MAX_HOLD_MINUTES", 120)
TICKER_COOLDOWN_SECONDS = _i("AUTOTRADER_TICKER_COOLDOWN_SECONDS", 180)
MIN_HOLD_SECONDS = _i("AUTOTRADER_MIN_HOLD_SECONDS", 60)

# Persistence files
BAL_FILE = os.path.join(AUTOTRADER_DIR, "autotrader_balance.json")
MODEL_FILE = os.path.join(AUTOTRADER_DIR, "model.npz")
TRADE_MEM = os.path.join(AUTOTRADER_DIR, "trade_memory.jsonl")

# Watchlist
TICKER_FILE = os.path.join(ROOT, "scanner", "tickers_clean.txt")

# Regime reference
MARKET_TICKER = _s("AUTOTRADER_MARKET_TICKER", "SPY")

# -------------------- Utilities --------------------
def now_ts() -> str:
    return datetime.now(timezone.utc).isoformat()

def post_discord(text: str):
    if not DISCORD_WEBHOOK:
        log.info("[DISCORD SKIP] %s", text)
        return
    try:
        requests.post(DISCORD_WEBHOOK, json={"content": text}, timeout=7)
    except Exception as e:
        log.warning("[DISCORD ERR] %s", e)

def write_trade_memory(obj: Dict[str, Any]):
    try:
        with open(TRADE_MEM, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")
    except Exception as e:
        log.warning("[MEM ERR] %s", e)

def load_tickers(path: str = TICKER_FILE) -> List[str]:
    if not os.path.exists(path):
        log.warning("[WATCHLIST] missing %s", path)
        return ["SPY"]

    out: List[str] = []
    bad_suffixes = (".WS", ".W", ".U", "-WS", "/WS")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip().upper()
            if not t:
                continue
            if any(t.endswith(s) for s in bad_suffixes):
                continue
            out.append(t)

    seen = set()
    deduped = []
    for t in out:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped or ["SPY"]

def _et_now():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return datetime.utcnow()

def in_trading_window() -> bool:
    et = _et_now()
    mins = et.hour * 60 + et.minute
    if EXTENDED_HOURS:
        return (4 * 60) <= mins <= (20 * 60)
    return (9 * 60 + 30) <= mins <= (16 * 60)

# -------------------- Finnhub fallback --------------------
def finnhub_candles_1m(ticker: str, lookback_minutes: int = 360) -> Optional[pd.DataFrame]:
    """
    Pull 1m candles from Finnhub for lookback window.
    Returns df with at least Close, and best-effort Volume if present (Finnhub provides v).
    """
    if not FINNHUB_API_KEY:
        return None
    try:
        now = int(time.time())
        frm = now - lookback_minutes * 60
        url = "https://finnhub.io/api/v1/stock/candle"
        params = {
            "symbol": ticker,
            "resolution": "1",
            "from": frm,
            "to": now,
            "token": FINNHUB_API_KEY,
        }
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        if data.get("s") != "ok":
            return None
        t = data.get("t") or []
        c = data.get("c") or []
        v = data.get("v") or []
        if not t or not c or len(t) != len(c):
            return None
        df = pd.DataFrame({"Close": c}, index=pd.to_datetime(t, unit="s"))
        if v and len(v) == len(c):
            df["Volume"] = v
        return df
    except Exception:
        return None

# -------------------- YFinance fetch + cache + global backoff --------------------
class MarketData:
    def __init__(self):
        self.cache: Dict[str, Tuple[float, pd.DataFrame]] = {}
        self.backoff_until: float = 0.0
        self.lock = threading.Lock()

    def _throttled(self) -> bool:
        return time.time() < self.backoff_until

    def _set_backoff(self, seconds: int):
        self.backoff_until = max(self.backoff_until, time.time() + max(1, seconds))

    def history(self, ticker: str) -> Optional[pd.DataFrame]:
        with self.lock:
            cached = self.cache.get(ticker)
            if cached:
                ts, df = cached
                if (time.time() - ts) <= CACHE_TTL_SECONDS:
                    return df

        if self._throttled():
            if BAR_INTERVAL.endswith("m"):
                df_fb = finnhub_candles_1m(ticker, lookback_minutes=360)
                if df_fb is not None and not df_fb.empty:
                    with self.lock:
                        self.cache[ticker] = (time.time(), df_fb)
                    return df_fb
            return None

        try:
            period = "5d" if BAR_INTERVAL.endswith("m") else f"{BAR_LOOKBACK_DAYS}d"

            df = yf.Ticker(ticker).history(
                period=period,
                interval=BAR_INTERVAL,
                auto_adjust=False,
            )
            if df is None or df.empty:
                return None

            df = df.rename(columns={c: str(c).title() for c in df.columns})

            if "Close" not in df.columns:
                return None

            with self.lock:
                self.cache[ticker] = (time.time(), df)
            return df

        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "too many requests" in msg or "rate limit" in msg:
                log.warning("[YF THROTTLE] %s: %s -> global backoff %ss", ticker, type(e).__name__, YF_BACKOFF_SECONDS)
                self._set_backoff(YF_BACKOFF_SECONDS)
                if BAR_INTERVAL.endswith("m"):
                    df_fb = finnhub_candles_1m(ticker, lookback_minutes=360)
                    if df_fb is not None and not df_fb.empty:
                        with self.lock:
                            self.cache[ticker] = (time.time(), df_fb)
                        return df_fb
            else:
                log.info("[YF SKIP] %s: %s", ticker, type(e).__name__)
            return None

# -------------------- Features (12 total) --------------------
# 1 ret1
# 2 ret5
# 3 ret15
# 4 sma_diff (10 vs 30)
# 5 rsi14 (0..1)
# 6 vol20 (annualized)
# 7 atr14_pct (ATR/price)
# 8 vol_spike (last vol / mean vol)
# 9 dollar_vol (sum vol last window * price)
# 10 vwap_diff (close - vwap30)/vwap30
# 11 mkt_ret5 (SPY)
# 12 mkt_sma_diff (SPY)

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))

def compute_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    try:
        if not all(c in df.columns for c in ("High", "Low", "Close")):
            return None
        high = pd.to_numeric(df["High"], errors="coerce")
        low = pd.to_numeric(df["Low"], errors="coerce")
        close = pd.to_numeric(df["Close"], errors="coerce")
        prev_close = close.shift(1)
        tr = pd.concat([(high - low).abs(),
                        (high - prev_close).abs(),
                        (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
        if pd.isna(atr):
            return None
        return float(atr)
    except Exception:
        return None

def safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    s = df.get(col)
    if s is None:
        return pd.Series(dtype=float)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()

def latest_price(df: pd.DataFrame) -> Optional[float]:
    close = safe_series(df, "Close")
    if close.empty:
        return None
    return float(close.iloc[-1])

def build_features_from_df(df: pd.DataFrame, market_ctx: Optional[Dict[str, float]] = None) -> pd.Series:
    close = safe_series(df, "Close")
    if close.empty:
        base = {
            "ret1": 0.0, "ret5": 0.0, "ret15": 0.0, "sma_diff": 0.0,
            "rsi14": 0.5, "vol20": 0.01, "atr14_pct": 0.01, "vol_spike": 1.0,
            "dollar_vol": 0.0, "vwap_diff": 0.0,
            "mkt_ret5": 0.0, "mkt_sma_diff": 0.0,
        }
        return pd.Series(base)

    # Returns
    ret1 = float(close.pct_change().iloc[-1]) if len(close) >= 2 else 0.0
    ret5 = float(close.pct_change(5).iloc[-1]) if len(close) >= 6 else 0.0
    ret15 = float(close.pct_change(15).iloc[-1]) if len(close) >= 16 else 0.0

    # SMA diff
    sma_fast = float(close.rolling(10).mean().iloc[-1]) if len(close) >= 10 else float(close.iloc[-1])
    sma_slow = float(close.rolling(30).mean().iloc[-1]) if len(close) >= 30 else float(close.iloc[-1])
    sma_diff = (sma_fast - sma_slow) / (abs(sma_slow) + 1e-9)

    # RSI
    rsi_val = 50.0
    if len(close) >= 14:
        rsi_series = compute_rsi(close)
        if not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]):
            rsi_val = float(rsi_series.iloc[-1])
    rsi14 = float(rsi_val / 100.0)

    # Volatility
    vol20 = 0.01
    if len(close) >= 20:
        v = close.pct_change().rolling(20).std().iloc[-1]
        if not pd.isna(v):
            vol20 = float(v * math.sqrt(252))

    # ATR percent
    atr = compute_atr(df, 14)
    px = float(close.iloc[-1])
    atr14_pct = float((atr / max(px, 1e-9)) if atr is not None else 0.01)

    # Volume spike + dollar vol
    vol = safe_series(df, "Volume")
    if vol.empty:
        vol_spike = 1.0
        dollar_vol = 0.0
    else:
        w = min(LIQ_WINDOW_BARS, len(vol))
        mean_vol = float(vol.iloc[-w:].mean()) if w > 0 else float(vol.mean())
        last_vol = float(vol.iloc[-1])
        vol_spike = float(last_vol / max(mean_vol, 1e-9))
        dollar_vol = float(vol.iloc[-w:].sum() * px)

    # VWAP diff (30 bars)
    vwap_diff = 0.0
    try:
        if not vol.empty:
            w = min(30, len(close), len(vol))
            c = close.iloc[-w:]
            vv = vol.iloc[-w:]
            vwap = float((c * vv).sum() / max(float(vv.sum()), 1e-9))
            vwap_diff = float((px - vwap) / max(abs(vwap), 1e-9))
    except Exception:
        vwap_diff = 0.0

    mkt_ret5 = float((market_ctx or {}).get("mkt_ret5", 0.0))
    mkt_sma_diff = float((market_ctx or {}).get("mkt_sma_diff", 0.0))

    # Clip to reduce crazy values from bad data
    def clip(x, lo, hi):
        try:
            return float(max(lo, min(hi, float(x))))
        except Exception:
            return float(0.0)

    return pd.Series(
        {
            "ret1": clip(ret1, -0.25, 0.25),
            "ret5": clip(ret5, -0.50, 0.50),
            "ret15": clip(ret15, -0.75, 0.75),
            "sma_diff": clip(sma_diff, -0.50, 0.50),
            "rsi14": clip(rsi14, 0.0, 1.0),
            "vol20": clip(vol20, 0.0, 5.0),
            "atr14_pct": clip(atr14_pct, 0.0, 0.50),
            "vol_spike": clip(vol_spike, 0.0, 50.0),
            "dollar_vol": clip(dollar_vol, 0.0, 1e12),
            "vwap_diff": clip(vwap_diff, -0.50, 0.50),
            "mkt_ret5": clip(mkt_ret5, -0.20, 0.20),
            "mkt_sma_diff": clip(mkt_sma_diff, -0.20, 0.20),
        }
    )

# -------------------- Online logistic regression with bias --------------------
class OnlineLogReg:
    """
    Binary classifier: y in {0,1}. Includes bias term by augmenting x with 1.0.
    """
    def __init__(self, n_features_no_bias: int, lr: float = LEARNING_RATE, l2: float = L2):
        self.n0 = int(n_features_no_bias)
        self.n = int(n_features_no_bias + 1)  # +bias
        self.w = np.zeros(self.n, dtype=float)
        self.lr = float(lr)
        self.l2 = float(l2)

    def _xb(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] != self.n0:
            raise ValueError(f"bad feature length: got {x.shape[0]} expected {self.n0}")
        return np.concatenate([x, np.array([1.0], dtype=float)])

    def predict_proba(self, x: np.ndarray) -> float:
        xb = self._xb(x)
        z = float(np.dot(self.w, xb))
        z = max(min(z, 35), -35)
        return 1.0 / (1.0 + math.exp(-z))

    def update(self, x: np.ndarray, y: int):
        xb = self._xb(x)
        p = self.predict_proba(x)
        grad = (p - y) * xb + self.l2 * self.w
        self.w -= self.lr * grad

    def save(self, path: str):
        np.savez(path, w=self.w, n0=np.array([self.n0], dtype=int))

    def load(self, path: str):
        if not os.path.exists(path):
            return
        try:
            data = np.load(path, allow_pickle=False)
            w = data.get("w")
            if w is None:
                return
            w = np.array(w, dtype=float)

            # Accept only exact shape; otherwise reinit to avoid subtle bugs
            if w.shape[0] != self.n:
                log.warning("[MODEL] shape mismatch %s (expected %s) -> reinit new model", w.shape, (self.n,))
                return

            self.w = w
            log.info("[MODEL] Loaded weights shape %s", self.w.shape)
        except Exception as e:
            log.warning("[MODEL] load failed -> reinit (%s)", e)
            return

# -------------------- Broker --------------------
@dataclass
class Position:
    qty: float
    avg_price: float  # cost basis per share including entry commission
    opened_ts: float

@dataclass
class Trade:
    ts: str
    ticker: str
    side: str
    qty: float
    price: float
    commission: float
    slippage: float
    pnl: float

class PaperBroker:
    def __init__(self, starting_cash: float = STARTING_CASH):
        self.starting_cash = float(starting_cash)
        self.cash = float(starting_cash)
        self.equity = float(starting_cash)
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []

        self.last_day: date = datetime.now(timezone.utc).date()
        self.day_start_equity: float = float(starting_cash)
        self.day_peak_equity: float = float(starting_cash)
        self.halted: bool = False

        self.daily_trade_count: Dict[str, int] = {}
        self.daily_realized_loss: float = 0.0

        self.last_prices: Dict[str, float] = {}

        self.load_balance()

    def load_balance(self):
        if not os.path.exists(BAL_FILE):
            self.cash = self.equity = float(self.starting_cash)
            self._new_day_reset(force=True)
            self.save_balance()
            log.info("[BROKER] No balance file, initializing to %.2f", self.starting_cash)
            return

        try:
            d = json.load(open(BAL_FILE, "r", encoding="utf-8"))
            val = float(d.get("equity", self.starting_cash))
        except Exception as e:
            log.warning("[BROKER] load error, resetting: %s", e)
            val = float(self.starting_cash)

        floor = max(1.0, self.starting_cash * 0.1)
        if val < floor:
            log.warning("[BROKER] Equity %.2f below floor %.2f -> reset", val, floor)
            val = float(self.starting_cash)

        self.cash = self.equity = float(val)
        self._new_day_reset(force=True)
        log.info("[BROKER] Loaded balance: %.2f", val)

    def save_balance(self):
        try:
            json.dump({"equity": float(self.equity)}, open(BAL_FILE, "w", encoding="utf-8"))
        except Exception as e:
            log.warning("[BROKER] save error: %s", e)

    def _new_day_reset(self, force: bool = False):
        today = datetime.now(timezone.utc).date()
        if force or today != self.last_day:
            self.last_day = today
            self.day_start_equity = float(self.equity)
            self.day_peak_equity = float(self.equity)
            self.halted = False
            self.daily_trade_count.clear()
            self.daily_realized_loss = 0.0
            log.info("[BROKER] New day -> reset risk counters (start_equity=%.2f)", self.day_start_equity)

    def mark_to_market(self, ticker: Optional[str] = None, price: Optional[float] = None):
        self._new_day_reset()

        if ticker and price is not None:
            self.last_prices[ticker] = float(price)

        eq = float(self.cash)
        for t, pos in self.positions.items():
            px = self.last_prices.get(t, pos.avg_price)
            eq += float(pos.qty) * float(px)

        self.equity = float(eq)
        self.day_peak_equity = max(self.day_peak_equity, self.equity)

        dd = (self.day_peak_equity - self.equity) / max(self.day_peak_equity, 1e-9)
        if dd > DAILY_MAX_DD:
            if not self.halted:
                log.warning("[RISK] Intraday DD %.3f exceeds DAILY_MAX_DD=%.3f -> halting.", dd, DAILY_MAX_DD)
            self.halted = True

        max_loss_dollars = self.day_start_equity * DAILY_MAX_RISK
        if self.daily_realized_loss > max_loss_dollars:
            if not self.halted:
                log.warning(
                    "[RISK] Realized loss %.2f exceeds daily cap %.2f (%.2f%% of start) -> halting.",
                    self.daily_realized_loss, max_loss_dollars, DAILY_MAX_RISK * 100.0,
                )
            self.halted = True

    def _apply_costs(self, px: float) -> Tuple[float, float]:
        slip = float(px) * (SLIPPAGE_BPS / 10000.0)
        return float(COMMISSION), float(slip)

    def can_trade_ticker(self, ticker: str) -> bool:
        return self.daily_trade_count.get(ticker, 0) < MAX_TRADES_PER_TICKER

    def buy(self, ts: str, ticker: str, target_usd: float, price: float) -> Optional[Trade]:
        if self.halted:
            return None
        if not self.can_trade_ticker(ticker):
            return None

        max_usd = self.equity * MAX_POS_FRAC
        target_usd = min(float(target_usd), float(max_usd))

        qty = math.floor(target_usd / max(price, 1e-9))
        if qty <= 0:
            return None

        commission, slip = self._apply_costs(price)
        fill_px = float(price) + float(slip)
        trade_cost = qty * fill_px + commission

        if trade_cost > self.cash:
            qty = math.floor(self.cash / max(fill_px, 1e-9))
            if qty <= 0:
                return None
            trade_cost = qty * fill_px + commission

        self.cash -= float(trade_cost)

        pos = self.positions.get(ticker)
        if pos is None:
            avg_with_fee = float(trade_cost) / float(qty)
            self.positions[ticker] = Position(qty=float(qty), avg_price=float(avg_with_fee), opened_ts=time.time())
        else:
            new_qty = float(pos.qty) + float(qty)
            total_cost_existing = float(pos.avg_price) * float(pos.qty)
            total_cost_new = float(trade_cost)
            pos.avg_price = (total_cost_existing + total_cost_new) / max(new_qty, 1e-9)
            pos.qty = new_qty

        self.daily_trade_count[ticker] = self.daily_trade_count.get(ticker, 0) + 1
        self.mark_to_market(ticker, price)

        tr = Trade(ts, ticker, "BUY", float(qty), float(fill_px), float(commission), float(slip), 0.0)
        self.trades.append(tr)
        return tr

    def sell_all(self, ts: str, ticker: str, price: float) -> Optional[Trade]:
        pos = self.positions.get(ticker)
        if pos is None or pos.qty <= 0:
            return None

        commission, slip = self._apply_costs(price)
        fill_px = float(price) - float(slip)
        proceeds = float(pos.qty) * float(fill_px) - float(commission)
        cost_basis = float(pos.qty) * float(pos.avg_price)
        pnl = float(proceeds - cost_basis)

        self.cash += float(proceeds)
        del self.positions[ticker]

        if pnl < 0:
            self.daily_realized_loss += abs(float(pnl))

        self.mark_to_market(ticker, price)

        tr = Trade(ts, ticker, "SELL", float(pos.qty), float(fill_px), float(commission), float(slip), float(pnl))
        self.trades.append(tr)
        return tr

# -------------------- Agent --------------------
FEATURE_KEYS = [
    "ret1", "ret5", "ret15", "sma_diff", "rsi14", "vol20",
    "atr14_pct", "vol_spike", "dollar_vol", "vwap_diff",
    "mkt_ret5", "mkt_sma_diff",
]
N_FEATURES = len(FEATURE_KEYS)

class AutoTraderAgent:
    def __init__(self):
        self.data = MarketData()
        self.broker = PaperBroker()

        self.model = OnlineLogReg(n_features_no_bias=N_FEATURES)
        self.model.load(MODEL_FILE)

        self.last_entry_features: Dict[str, List[float]] = {}
        self.last_trade_ts: Dict[str, float] = {}

        self.lock = threading.Lock()
        self._warmup_done = False

        # market context cache
        self._mkt_ctx: Dict[str, float] = {"mkt_ret5": 0.0, "mkt_sma_diff": 0.0}
        self._mkt_ctx_ts: float = 0.0

    def _cooldown_ok(self, ticker: str) -> bool:
        last = self.last_trade_ts.get(ticker, 0.0)
        return (time.time() - last) >= max(0, TICKER_COOLDOWN_SECONDS)

    def _ensure_market_ctx(self):
        # refresh market context at most once per minute
        if (time.time() - self._mkt_ctx_ts) < 55:
            return
        dfm = self.data.history(MARKET_TICKER)
        if dfm is None:
            return
        feats_m = build_features_from_df(dfm, market_ctx=None)
        self._mkt_ctx = {
            "mkt_ret5": float(feats_m.get("ret5", 0.0)),
            "mkt_sma_diff": float(feats_m.get("sma_diff", 0.0)),
        }
        self._mkt_ctx_ts = time.time()

    def warmup(self):
        self._ensure_market_ctx()
        df = self.data.history(MARKET_TICKER)
        if df is None:
            return
        feats = build_features_from_df(df, market_ctx=self._mkt_ctx)
        x = np.array([float(feats[k]) for k in FEATURE_KEYS], dtype=float)
        # neutral update to break symmetry
        self.model.update(x, 0)
        self._warmup_done = True
        log.info("[AGENT] Warmup done (features=%d)", N_FEATURES)

    def _passes_quality_filters(self, ticker: str, df: pd.DataFrame, px: float) -> bool:
        if px <= 0:
            return False
        if px < MIN_PRICE or px > MAX_PRICE:
            return False

        close = safe_series(df, "Close")
        if len(close) < MIN_BARS:
            return False

        vol = safe_series(df, "Volume")
        if vol.empty:
            # if no volume column, allow but liquidity gating is disabled
            return True

        w = min(LIQ_WINDOW_BARS, len(vol))
        avg_vol = float(vol.iloc[-w:].mean()) if w > 0 else float(vol.mean())
        if avg_vol < MIN_AVG_VOL:
            return False

        dollar_vol = float(vol.iloc[-w:].sum() * px)
        if dollar_vol < MIN_DOLLAR_VOL:
            return False

        return True

    def step_on_ticker(self, ticker: str, scans_done: int = 0):
        if not in_trading_window():
            return

        self._ensure_market_ctx()

        df = self.data.history(ticker)
        if df is None:
            return

        px = latest_price(df)
        if px is None:
            return

        # Always mark to market for held positions even if filters fail
        self.broker.mark_to_market(ticker, px)
        if self.broker.halted:
            return

        ts = now_ts()

        with self.lock:
            pos = self.broker.positions.get(ticker)

        # If not holding, apply quality filters before feature compute/decide
        if pos is None:
            if not self._passes_quality_filters(ticker, df, px):
                return

        feats = build_features_from_df(df, market_ctx=self._mkt_ctx)
        x = np.array([float(feats[k]) for k in FEATURE_KEYS], dtype=float)

        # model score
        prob = float(self.model.predict_proba(x))
        xb = self.model._xb(x)
        score = float(np.dot(self.model.w, xb))
        score = max(min(score, 35.0), -35.0)

        # epsilon with optional decay
        eps = float(EPSILON)
        if EPSILON_DECAY > 0:
            eps = float(eps * math.exp(-float(EPSILON_DECAY) * float(scans_done)))
            eps = max(0.01, min(0.50, eps))

        # decide: exploration or gated thresholds
        if np.random.random() < eps:
            sig = int(np.random.choice([1, 0, -1]))
        else:
            edge = abs(prob - 0.5)
            if edge < MIN_EDGE:
                sig = 0
            else:
                if prob >= MIN_PROB_LONG:
                    sig = 1
                elif prob <= MAX_PROB_SHORT:
                    sig = -1
                else:
                    sig = 0

        with self.lock:
            # ----- Exit logic if holding -----
            pos = self.broker.positions.get(ticker)
            if pos is not None:
                entry = pos.avg_price
                stop_hit = px <= entry * (1 - STOP_LOSS_PCT)
                tp_hit = px >= entry * (1 + TAKE_PROFIT_PCT)
                held_seconds = time.time() - pos.opened_ts
                held_minutes = held_seconds / 60.0
                time_exit = held_minutes >= max(1, MAX_HOLD_MINUTES)

                # Conservative: do not allow pure "signal" exits unless minimum hold has elapsed AND the signal is strong
                sig_exit = (sig == -1) and (held_seconds >= MIN_HOLD_SECONDS) and (prob <= MAX_PROB_SHORT)

                exit_reason = "stop" if stop_hit else "tp" if tp_hit else "signal" if sig_exit else "time"

                if stop_hit or tp_hit or sig_exit or time_exit:
                    tr = self.broker.sell_all(ts, ticker, px)
                    if tr:
                        log.info(
                            "[EXIT] ticker=%s reason=%s score=%.5f prob=%.5f pnl=%.2f hold_secs=%.1f",
                            ticker, exit_reason, score, prob, tr.pnl, held_seconds,
                        )
                        msg = f"📉 SELL {ticker} qty={tr.qty:.2f} @ {tr.price:.4f} | pnl={tr.pnl:.2f} | equity={self.broker.equity:.2f}"
                        log.info(msg)
                        post_discord(msg)

                        entry_features = self.last_entry_features.pop(ticker, None)
                        if entry_features is not None:
                            y = 1 if tr.pnl > 0 else 0
                            try:
                                w_before = self.model.w.copy()
                                self.model.update(np.array(entry_features, dtype=float), y)
                                delta = float(np.linalg.norm(self.model.w - w_before))
                                log.info("[LEARN] y=%s | weight_delta=%.6f", y, delta)
                            except Exception as e:
                                log.warning("[LEARN ERR] %s", e)

                            write_trade_memory(
                                {
                                    "ts": ts,
                                    "ticker": ticker,
                                    "side": "SELL",
                                    "price": tr.price,
                                    "qty": tr.qty,
                                    "pnl": tr.pnl,
                                    "entry_features": entry_features,
                                    "label": y,
                                    "exit_reason": exit_reason,
                                    "prob": prob,
                                    "score": score,
                                }
                            )

                        self.last_trade_ts[ticker] = time.time()
                        self.broker.save_balance()
                        self.model.save(MODEL_FILE)
                return  # done for held ticker

            # ----- Entry logic -----
            if sig == 1:
                if len(self.broker.positions) >= MAX_OPEN_POS:
                    return
                if not self._cooldown_ok(ticker):
                    return
                if not self.broker.can_trade_ticker(ticker):
                    return

                feature_summary = {k: round(float(feats.get(k, 0.0)), 6) for k in FEATURE_KEYS}
                log.info(
                    "[DECIDE] ticker=%s sig=%s score=%.5f prob=%.5f eps=%.4f open_positions=%d equity=%.2f feats=%s",
                    ticker, sig, score, prob, eps, len(self.broker.positions), self.broker.equity,
                    json.dumps(feature_summary, separators=(",", ":")),
                )

                target_usd = max(1.0, self.broker.equity * TARGET_POS_FRAC)
                tr = self.broker.buy(ts, ticker, target_usd, px)
                if tr:
                    self.last_entry_features[ticker] = [float(xi) for xi in x.tolist()]
                    msg = f"📈 BUY {ticker} qty={tr.qty:.2f} @ {tr.price:.4f} | equity={self.broker.equity:.2f}"
                    log.info(msg)
                    post_discord(msg)

                    write_trade_memory(
                        {
                            "ts": ts,
                            "ticker": ticker,
                            "side": "BUY",
                            "price": tr.price,
                            "qty": tr.qty,
                            "features": self.last_entry_features[ticker],
                            "prob": prob,
                            "score": score,
                        }
                    )

                    self.last_trade_ts[ticker] = time.time()
                    self.broker.save_balance()
                    self.model.save(MODEL_FILE)

    def scan_loop(self):
        log.info("[AGENT] Starting scan loop, interval %s", SCAN_INTERVAL)
        if not self._warmup_done:
            self.warmup()

        scan_index = 0
        scans_done = 0

        while True:
            try:
                tickers = load_tickers()
                n = len(tickers)

                # Always refresh open positions first
                open_list = list(self.broker.positions.keys())
                for t in open_list:
                    self.step_on_ticker(t, scans_done=scans_done)

                if not in_trading_window():
                    if scans_done % max(1, HEARTBEAT_EVERY_N_SCANS) == 0:
                        et = _et_now()
                        log.info("[HEARTBEAT] market window closed (ET=%s) equity=%.2f open=%d",
                                 et.strftime("%H:%M"), self.broker.equity, len(self.broker.positions))
                    time.sleep(120)
                    scans_done += 1
                    continue

                # Round-robin chunk
                chunk: List[str] = []
                for _ in range(min(MAX_TICKERS_PER_SCAN, n)):
                    chunk.append(tickers[scan_index % n])
                    scan_index += 1

                log.info("[SCAN] chunk=%d first=%s last=%s open=%d halted=%s backoff=%s",
                         len(chunk), chunk[0], chunk[-1], len(self.broker.positions),
                         self.broker.halted, int(max(0, self.data.backoff_until - time.time())))

                for t in chunk:
                    self.step_on_ticker(t, scans_done=scans_done)

                scans_done += 1
                if scans_done % max(1, HEARTBEAT_EVERY_N_SCANS) == 0:
                    log.info("[HEARTBEAT] scans=%d equity=%.2f open=%d halted=%s eps=%.4f",
                             scans_done, self.broker.equity, len(self.broker.positions),
                             self.broker.halted,
                             (EPSILON * math.exp(-EPSILON_DECAY * scans_done) if EPSILON_DECAY > 0 else EPSILON))

                time.sleep(SCAN_INTERVAL + float(np.random.uniform(0, 2.5)))

            except Exception as e:
                log.warning("[SCAN LOOP ERR] %s", e)
                time.sleep(5)

# -------------------- TCP command listener + FastAPI webhook --------------------
class CommandServer(threading.Thread):
    def __init__(self, host: str = "127.0.0.1", port: int = CMD_PORT, agent: AutoTraderAgent = None):
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self.agent = agent
        import socket
        self.socket_mod = socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    def run(self):
        try:
            self.sock.bind((self.host, self.port))
        except OSError as e:
            log.warning("[CMD] Failed to bind %s:%s -> %s (continuing without cmd server)", self.host, self.port, e)
            return
        self.sock.listen(5)
        log.info("[CMD] Listening on %s:%s", self.host, self.port)
        while True:
            try:
                conn, _addr = self.sock.accept()
                data = conn.recv(256).decode(errors="ignore").strip()
                if data:
                    resp = self.handle_command(data)
                    conn.sendall((resp + "\n").encode())
                conn.close()
            except Exception as e:
                log.warning("[CMD ERR] %s", e)

    def handle_command(self, text: str) -> str:
        parts = text.split()
        if not parts:
            return "ERR empty"
        cmd = parts[0].lower()

        try:
            if cmd == "setcash" and len(parts) >= 2:
                amt = float(parts[1])
                with self.agent.lock:
                    self.agent.broker.cash = self.agent.broker.equity = amt
                    self.agent.broker.positions.clear()
                    self.agent.broker._new_day_reset(force=True)
                    self.agent.broker.save_balance()
                post_discord(f"💰 Balance reset ${amt:.2f}")
                return f"OK cash={amt:.2f}"

            elif cmd in ("in", "out") and len(parts) >= 3:
                t = parts[1].upper()
                p = float(parts[2])
                ts = now_ts()

                if cmd == "in":
                    with self.agent.lock:
                        if len(self.agent.broker.positions) >= MAX_OPEN_POS:
                            return "ERR max_open_pos"
                        tr = self.agent.broker.buy(ts, t, self.agent.broker.equity * TARGET_POS_FRAC, p)
                        if tr:
                            # Ensure entry features length matches new model
                            self.agent.last_entry_features[t] = self.agent.last_entry_features.get(t, [0.0] * N_FEATURES)
                            post_discord(f"CMD BUY {t} qty={tr.qty:.2f} @ {tr.price:.4f}")
                            self.agent.broker.save_balance()
                            self.agent.model.save(MODEL_FILE)
                            return f"OK equity={self.agent.broker.equity:.2f}"
                    return "ERR buy failed"

                if cmd == "out":
                    with self.agent.lock:
                        tr = self.agent.broker.sell_all(ts, t, p)
                        if tr:
                            y = 1 if tr.pnl > 0 else 0
                            entry_f = self.agent.last_entry_features.pop(t, None)
                            if entry_f is not None and len(entry_f) == N_FEATURES:
                                try:
                                    self.agent.model.update(np.array(entry_f, dtype=float), y)
                                except Exception:
                                    pass
                            write_trade_memory({"ts": ts, "ticker": t, "side": "SELL", "price": tr.price, "qty": tr.qty, "pnl": tr.pnl, "label": y})
                            post_discord(f"CMD SELL {t} @ {tr.price:.4f} pnl={tr.pnl:.2f}")
                            self.agent.broker.save_balance()
                            self.agent.model.save(MODEL_FILE)
                            return f"OK equity={self.agent.broker.equity:.2f}"
                    return "ERR sell failed"

            return "ERR unknown"

        except Exception as e:
            return f"ERR {e}"

# FastAPI webhook
app = FastAPI()

class TradePayload(BaseModel):
    cmd: str
    ticker: str
    price: float

_global_server: Optional[CommandServer] = None

@app.get("/health")
async def health():
    return {"status": "ok", "equity": agent.broker.equity if "agent" in globals() else STARTING_CASH}

@app.post("/webhook")
async def webhook(p: TradePayload):
    if _global_server is None:
        raise HTTPException(status_code=503, detail="command server not ready")
    resp = _global_server.handle_command(f"{p.cmd} {p.ticker} {p.price}")
    return {"response": resp}

# -------------------- Boot --------------------
if __name__ == "__main__":
    log.info("[BOOT] Starting AutoTrader agent")
    agent = AutoTraderAgent()

    t = threading.Thread(target=agent.scan_loop, daemon=True)
    t.start()

    cmd_srv = CommandServer(agent=agent)
    cmd_srv.start()
    _global_server = cmd_srv

    post_discord(f"🚀 AutoTrader started | equity=${agent.broker.equity:.2f} | window={'EXT' if EXTENDED_HOURS else 'REG'}")

    try:
        uvicorn.run(app, host="127.0.0.1", port=WEBHOOK_PORT)
    except OSError as e:
        log.warning("[WEBHOOK] Failed to bind 127.0.0.1:%s -> %s (continuing scan loop only)", WEBHOOK_PORT, e)
        while True:
            time.sleep(3600)
