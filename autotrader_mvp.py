#!/usr/bin/env python3
"""
AutoTrader — Online learning paper-trading agent (immediate learning + trading)

Place at: ~/pctradescan-app/autotrader/autotrader_mvp.py
Requires .env in ~/pctradescan-app/.env with AUTOTRADER_* keys.

Behavior:
 - Scans tickers from scanner/tickers_clean.txt (round-robin chunks)
 - Builds simple features (ret1, sma_diff, rsi14, vol20)
 - Uses OnlineLogReg to output signals (1 buy, -1 sell/exit, 0 hold)
 - Executes paper trades, persists balance and model weights
 - Records each trade to trade_memory.jsonl
 - Posts alerts to AUTOTRADER_DISCORD_WEBHOOK
"""

import os
import time
import json
import math
import threading
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone, date

import numpy as np
import pandas as pd
import yfinance as yf
import requests
import logging

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
from dotenv import dotenv_values

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# -------------------- Config & paths --------------------
ROOT = os.path.expanduser("~/pctradescan-app")
AUTOTRADER_DIR = os.path.join(ROOT, "autotrader")
os.makedirs(AUTOTRADER_DIR, exist_ok=True)

CFG = dotenv_values(os.path.join(ROOT, ".env"))
STARTING_CASH = float(CFG.get("AUTOTRADER_STARTING_CASH", 1500.0))
CMD_PORT = int(CFG.get("AUTOTRADER_COMMAND_PORT", 9999))
WEBHOOK_PORT = int(CFG.get("AUTOTRADER_WEBHOOK_PORT", 8090))
DISCORD_WEBHOOK = CFG.get("AUTOTRADER_DISCORD_WEBHOOK", "").strip()

# Scanner params
SCAN_INTERVAL = int(CFG.get("AUTOTRADER_SCAN_INTERVAL", 60))   # seconds between scan cycles
BAR_INTERVAL = CFG.get("AUTOTRADER_BAR_INTERVAL", "1m")        # 1m candles by default
BAR_LOOKBACK = int(CFG.get("AUTOTRADER_BAR_LOOKBACK", 5))      # for 1m: last 5 days
MAX_TICKERS_PER_SCAN = int(CFG.get("AUTOTRADER_MAX_TICKERS_PER_SCAN", 60))
YF_BACKOFF_SECONDS = int(CFG.get("AUTOTRADER_YF_BACKOFF_SECONDS", 5))
HEARTBEAT_EVERY_N_SCANS = int(CFG.get("AUTOTRADER_HEARTBEAT_EVERY_N_SCANS", 20))

# Learning hyperparams
EPSILON = float(CFG.get("AUTOTRADER_EPSILON", 0.35))           # more exploration = more trades
LEARNING_RATE = float(CFG.get("AUTOTRADER_LR", 0.02))
L2 = float(CFG.get("AUTOTRADER_L2", 1e-4))

# Risk/sizing
MAX_POS_FRAC = float(CFG.get("AUTOTRADER_MAX_POS_FRAC", 0.3))
TRADE_RISK_PCT = float(CFG.get("AUTOTRADER_TRADE_RISK_PCT", 0.02))
COMMISSION = float(CFG.get("AUTOTRADER_COMMISSION", 0.5))
SLIPPAGE_BPS = float(CFG.get("AUTOTRADER_SLIPPAGE_BPS", 1.0))

# Stop/TP
STOP_LOSS_PCT = float(CFG.get("AUTOTRADER_STOP_LOSS_PCT", 0.03))
TAKE_PROFIT_PCT = float(CFG.get("AUTOTRADER_TAKE_PROFIT_PCT", 0.06))
DAILY_MAX_DD = float(CFG.get("AUTOTRADER_DAILY_MAX_DD", 0.03))

# Persistence files
BAL_FILE = os.path.join(AUTOTRADER_DIR, "autotrader_balance.json")
MODEL_FILE = os.path.join(AUTOTRADER_DIR, "model.npz")
TRADE_MEM = os.path.join(AUTOTRADER_DIR, "trade_memory.jsonl")

# Watchlist file (clean list)
TICKER_FILE = os.path.join(ROOT, "scanner", "tickers_clean.txt")


# -------------------- Utilities --------------------
def now_ts() -> str:
    """UTC ISO timestamp, timezone-aware."""
    return datetime.now(timezone.utc).isoformat()


def post_discord(text: str):
    """Send a plain text message to the AutoTrader Discord webhook."""
    if not DISCORD_WEBHOOK:
        print("[DISCORD SKIP]", text)
        return
    try:
        requests.post(DISCORD_WEBHOOK, json={"content": text}, timeout=5)
    except Exception as e:
        print("[DISCORD ERR]", e)


def write_trade_memory(obj: Dict[str, Any]):
    """Append a single trade / event record as JSON to trade_memory.jsonl."""
    try:
        with open(TRADE_MEM, "a") as f:
            f.write(json.dumps(obj) + "\n")
    except Exception as e:
        print("[MEM ERR]", e)


def load_tickers(path: str = TICKER_FILE):
    """Load + sanitize tickers, de-dupe, skip obvious non-Yahoo formats."""
    if not os.path.exists(path):
        print(f"[WATCHLIST] missing {path}")
        return ["SPY"]

    out = []
    bad_suffixes = (".WS", ".W", ".U", "-WS", "/WS")
    with open(path, "r") as f:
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
    return deduped


def safe_history(ticker: str):
    """
    Fetch bars without letting delisted / missing tickers stall scans.
    For intraday intervals (ending in 'm'), use a short recent period.
    Backoff ONLY when throttled.
    Returns df or None.
    """
    try:
        if BAR_INTERVAL.endswith("m"):
            period = "5d"
        else:
            period = f"{BAR_LOOKBACK}d"

        df = yf.Ticker(ticker).history(
            period=period,
            interval=BAR_INTERVAL,
            auto_adjust=False,
        )
        if df is None or df.empty or "Close" not in df.columns:
            return None
        return df
    except Exception as e:
        msg = str(e).lower()
        if "429" in msg or "too many requests" in msg or "rate limit" in msg:
            print(f"[YF THROTTLE] {ticker}: {type(e).__name__} -> sleep {YF_BACKOFF_SECONDS}s")
            time.sleep(YF_BACKOFF_SECONDS)
        else:
            print(f"[YF SKIP] {ticker}: {type(e).__name__}")
        return None


# -------------------- Simple online logistic regression --------------------
class OnlineLogReg:
    def __init__(self, n_features: int, lr: float = LEARNING_RATE, l2: float = L2):
        self.n = n_features
        self.w = np.zeros(self.n, dtype=float)
        self.lr = lr
        self.l2 = l2

    def predict_proba(self, x: np.ndarray) -> float:
        z = float(np.dot(self.w, x))
        z = max(min(z, 35), -35)
        return 1.0 / (1.0 + math.exp(-z))

    def predict_signal(self, x: np.ndarray, th_long: float = 0.52, th_short: float = 0.48) -> int:
        p = self.predict_proba(x)
        if p >= th_long:
            return 1
        if p <= th_short:
            return -1
        return 0

    def update(self, x: np.ndarray, y: int):
        p = self.predict_proba(x)
        grad = (p - y) * x + self.l2 * self.w
        self.w -= self.lr * grad

    def save(self, path: str):
        np.savez(path, w=self.w)

    def load(self, path: str):
        if os.path.exists(path):
            data = np.load(path)
            self.w = data["w"]
            print("[MODEL] Loaded weights shape", self.w.shape)


# -------------------- Broker & execution --------------------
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
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.equity = starting_cash
        self.position = 0.0
        self.avg_price = 0.0
        self.trades = []
        self.day_peak = self.equity
        self.halted = False
        self.last_day: date = datetime.now(timezone.utc).date()
        self.load_balance()

    def load_balance(self):
        if not os.path.exists(BAL_FILE):
            self.cash = self.equity = self.starting_cash
            self.save_balance()
            print("[BROKER] No balance file, initializing to", self.starting_cash)
            return

        try:
            d = json.load(open(BAL_FILE))
            val = float(d.get("equity", self.starting_cash))
        except Exception as e:
            print("[BROKER] load error, resetting:", e)
            self.cash = self.equity = self.starting_cash
            self.save_balance()
            return

        floor = max(1.0, self.starting_cash * 0.1)
        if val < floor:
            print(f"[BROKER] Equity {val} below floor {floor}, resetting to starting_cash={self.starting_cash}")
            self.cash = self.equity = self.starting_cash
            self.save_balance()
        else:
            self.cash = self.equity = val
            print("[BROKER] Loaded balance:", val)

    def save_balance(self):
        try:
            json.dump({"equity": float(self.equity)}, open(BAL_FILE, "w"))
        except Exception as e:
            print("[BROKER] save error:", e)

    def mark_to_market(self, price: float):
        today = datetime.now(timezone.utc).date()
        if today != self.last_day:
            self.last_day = today
            self.day_peak = self.equity
            self.halted = False
            print("[BROKER] New day -> reset halted/day_peak")

        self.equity = self.cash + self.position * price
        self.day_peak = max(self.day_peak, self.equity)

        dd = (self.day_peak - self.equity) / max(self.day_peak, 1e-9)
        if dd > DAILY_MAX_DD:
            self.halted = True

    def _apply_costs(self, px: float) -> Tuple[float, float]:
        slip = px * (SLIPPAGE_BPS / 10000.0)
        return COMMISSION, slip

    def buy_shares(self, ts: str, ticker: str, target_usd: float, price: float) -> Optional[Trade]:
        if self.halted:
            return None
        max_shares = (self.equity * MAX_POS_FRAC) / max(price, 1e-9)
        qty = math.floor(min(max_shares, target_usd / max(price, 1e-9)))
        if qty <= 0:
            return None

        commission, slip = self._apply_costs(price)
        fill_px = price + slip
        cost = qty * fill_px + commission
        if cost > self.cash:
            qty = math.floor(self.cash / (fill_px + 1e-9))
            if qty <= 0:
                return None
            cost = qty * fill_px + commission

        prev_pos = self.position
        self.cash -= cost
        if prev_pos == 0:
            self.avg_price = fill_px
        else:
            self.avg_price = (self.avg_price * abs(prev_pos) + fill_px * qty) / (abs(prev_pos) + qty)
        self.position += qty
        self.mark_to_market(price)
        trade = Trade(ts, ticker, "BUY", qty, fill_px, commission, slip, 0.0)
        self.trades.append(trade)
        return trade

    def sell_all(self, ts: str, ticker: str, price: float) -> Optional[Trade]:
        if self.position <= 0:
            return None
        commission, slip = self._apply_costs(price)
        fill_px = price - slip
        proceeds = self.position * fill_px - commission
        pnl = proceeds - (self.position * self.avg_price)
        qty = self.position
        self.cash += proceeds
        self.position = 0.0
        self.avg_price = 0.0
        self.mark_to_market(price)
        trade = Trade(ts, ticker, "SELL", qty, fill_px, commission, slip, pnl)
        self.trades.append(trade)
        return trade


# -------------------- Feature engineering --------------------
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))


def build_features_from_df(df: pd.DataFrame) -> pd.Series:
    if "Close" not in df.columns:
        return pd.Series({"ret1": 0.0, "sma_diff": 0.0, "rsi14": 0.5, "vol20": 0.01})

    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return pd.Series({"ret1": 0.0, "sma_diff": 0.0, "rsi14": 0.5, "vol20": 0.01})

    ret1 = close.pct_change().iloc[-1] if len(close) >= 2 else 0.0

    sma_fast = close.rolling(10).mean().iloc[-1] if len(close) >= 10 else close.iloc[-1]
    sma_slow = close.rolling(30).mean().iloc[-1] if len(close) >= 30 else close.iloc[-1]
    sma_diff = (sma_fast - sma_slow) / (abs(sma_slow) + 1e-9)

    rsi_series = compute_rsi(close) if len(close) >= 14 else None
    rsi_val = rsi_series.iloc[-1] if rsi_series is not None and not rsi_series.empty else 50.0

    vol20 = (
        close.pct_change().rolling(20).std().iloc[-1] * math.sqrt(252)
        if len(close) >= 20 else 0.01
    )

    return pd.Series(
        {
            "ret1": float(ret1),
            "sma_diff": float(sma_diff),
            "rsi14": float(rsi_val / 100.0),
            "vol20": float(vol20),
        }
    )


# -------------------- Agent core --------------------
class AutoTraderAgent:
    def __init__(self):
        self.broker = PaperBroker()
        self.model = OnlineLogReg(n_features=4)
        self.model_warmup_done = False
        if os.path.exists(MODEL_FILE):
            self.model.load(MODEL_FILE)
        self.last_entry_features: Dict[str, list] = {}
        self.open_ticker: Optional[str] = None
        self.lock = threading.Lock()

    def warmup(self, sample_ticker: str = "SPY"):
        try:
            df = safe_history(sample_ticker)
            if df is not None:
                df = df.rename(columns={c: str(c).title() for c in df.columns})
                feats = build_features_from_df(df)
                x = np.array(
                    [feats["ret1"], feats["sma_diff"], feats["rsi14"], feats["vol20"]],
                    dtype=float,
                )
                self.model.update(x, 0)
                self.model_warmup_done = True
                print("[AGENT] Warmup done")
        except Exception as e:
            print("[AGENT] Warmup error", e)

    def _latest_price(self, df: pd.DataFrame) -> Optional[float]:
        if "Close" not in df.columns:
            return None
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna()
        if close.empty:
            return None
        return float(close.iloc[-1])

    def step_on_ticker(self, ticker: str):
        try:
            df = safe_history(ticker)
            if df is None:
                return

            df = df.rename(columns={c: str(c).title() for c in df.columns})
            feats = build_features_from_df(df)
            x = np.array(
                [feats["ret1"], feats["sma_diff"], feats["rsi14"], feats["vol20"]],
                dtype=float,
            )

            price = self._latest_price(df)
            if price is None:
                return

            # Exploration vs policy (looser thresholds for more trades)
            if np.random.random() < EPSILON:
                sig = np.random.choice([1, 0, -1])
            else:
                sig = self.model.predict_signal(x, th_long=0.51, th_short=0.49)

            ts = now_ts()

            with self.lock:
                if self.broker.position <= 0 and sig == 1:
                    target_usd = max(1.0, self.broker.equity * 0.15)
                    trade = self.broker.buy_shares(ts, ticker, target_usd, price)
                    if trade:
                        self.open_ticker = ticker
                        self.last_entry_features[ticker] = x.tolist()
                        msg = f"📈 BUY {ticker} qty={trade.qty} @ {trade.price:.4f} | equity={self.broker.equity:.2f}"
                        print(msg)
                        post_discord(msg)
                        write_trade_memory(
                            {
                                "ts": ts,
                                "ticker": ticker,
                                "side": "BUY",
                                "price": trade.price,
                                "qty": trade.qty,
                                "features": self.last_entry_features[ticker],
                            }
                        )
                        self.broker.save_balance()
                        self.model.save(MODEL_FILE)

                elif self.broker.position > 0 and self.open_ticker == ticker:
                    entry = self.broker.avg_price if self.broker.avg_price else None
                    if entry:
                        stop_hit = price <= entry * (1 - STOP_LOSS_PCT)
                        tp_hit = price >= entry * (1 + TAKE_PROFIT_PCT)
                        if stop_hit or tp_hit or sig == -1:
                            trade = self.broker.sell_all(ts, ticker, price)
                            if trade:
                                self.open_ticker = None
                                msg = (
                                    f"📉 SELL {ticker} qty={trade.qty} @ {trade.price:.4f} "
                                    f"| pnl={trade.pnl:.2f} | equity={self.broker.equity:.2f}"
                                )
                                print(msg)
                                post_discord(msg)

                                entry_features = self.last_entry_features.pop(ticker, None)
                                if entry_features is not None:
                                    y = 1 if trade.pnl > 0 else 0
                                    try:
                                        self.model.update(
                                            np.array(entry_features, dtype=float), y
                                        )
                                    except Exception as e:
                                        print("[LEARN ERR]", e)

                                    write_trade_memory(
                                        {
                                            "ts": ts,
                                            "ticker": ticker,
                                            "side": "SELL",
                                            "price": trade.price,
                                            "qty": trade.qty,
                                            "pnl": trade.pnl,
                                            "entry_features": entry_features,
                                            "label": y,
                                        }
                                    )

                                self.broker.save_balance()
                                self.model.save(MODEL_FILE)

                self.broker.mark_to_market(price)

        except Exception as e:
            print("[STEP ERR]", ticker, e)

    def scan_loop(self):
        print("[AGENT] Starting scan loop, interval", SCAN_INTERVAL)
        if not self.model_warmup_done:
            self.warmup()

        scan_index = 0
        scans_done = 0

        while True:
            try:
                tickers = load_tickers()
                n = len(tickers)
                if n == 0:
                    tickers = ["SPY"]
                    n = 1

                # If we have an open position, always refresh that ticker first
                if self.open_ticker and self.open_ticker in tickers:
                    self.step_on_ticker(self.open_ticker)

                chunk: list[str] = []
                for _ in range(min(MAX_TICKERS_PER_SCAN, n)):
                    chunk.append(tickers[scan_index % n])
                    scan_index += 1

                print(f"[SCAN] chunk size={len(chunk)} first={chunk[0]} last={chunk[-1]}")

                for t in chunk:
                    if t == self.open_ticker:
                        continue
                    self.step_on_ticker(t)

                scans_done += 1
                if scans_done % max(1, HEARTBEAT_EVERY_N_SCANS) == 0:
                    print(
                        f"[HEARTBEAT] scans={scans_done} equity={self.broker.equity:.2f} halted={self.broker.halted}"
                    )

                time.sleep(SCAN_INTERVAL + np.random.uniform(0, 2.5))

            except Exception as e:
                print("[SCAN LOOP ERR]", e)
                time.sleep(5)


# -------------------- TCP command listener and FastAPI webhook --------------------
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
            print(f"[CMD] Failed to bind {self.host}:{self.port} -> {e}")
            return
        self.sock.listen(5)
        print(f"[CMD] Listening on {self.host}:{self.port}")
        while True:
            try:
                conn, addr = self.sock.accept()
                data = conn.recv(256).decode().strip()
                if data:
                    resp = self.handle_command(data)
                    conn.sendall((resp + "\n").encode())
                conn.close()
            except Exception as e:
                print("[CMD ERR]", e)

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
                    self.agent.broker.save_balance()
                post_discord(f"💰 Balance reset ${amt:.2f}")
                return f"OK cash={amt:.2f}"

            elif cmd in ("in", "out") and len(parts) >= 3:
                t = parts[1].upper()
                p = float(parts[2])
                ts = now_ts()

                if cmd == "in":
                    with self.agent.lock:
                        trade = self.agent.broker.buy_shares(
                            ts, t, self.agent.broker.equity * 0.10, p
                        )
                        if trade:
                            self.agent.open_ticker = t
                            self.agent.last_entry_features[t] = [0.0, 0.0, 0.0, 0.0]
                            write_trade_memory(
                                {
                                    "ts": ts,
                                    "ticker": t,
                                    "side": "BUY",
                                    "price": trade.price,
                                    "qty": trade.qty,
                                }
                            )
                            post_discord(f"CMD BUY {t} @ {trade.price:.4f}")
                            self.agent.broker.save_balance()
                            self.agent.model.save(MODEL_FILE)
                            return f"OK EQUITY={self.agent.broker.equity:.2f}"
                    return "ERR buy failed"

                elif cmd == "out":
                    with self.agent.lock:
                        trade = self.agent.broker.sell_all(ts, t, p)
                        if trade:
                            y = 1 if trade.pnl > 0 else 0
                            entry_f = self.agent.last_entry_features.pop(t, None)
                            if entry_f is not None:
                                try:
                                    self.agent.model.update(
                                        np.array(entry_f, dtype=float), y
                                    )
                                except Exception:
                                    pass
                            write_trade_memory(
                                {
                                    "ts": ts,
                                    "ticker": t,
                                    "side": "SELL",
                                    "price": trade.price,
                                    "qty": trade.qty,
                                    "pnl": trade.pnl,
                                    "label": y,
                                }
                            )
                            post_discord(
                                f"CMD SELL {t} @ {trade.price:.4f} pnl={trade.pnl:.2f}"
                            )
                            self.agent.broker.save_balance()
                            self.agent.model.save(MODEL_FILE)
                            self.agent.open_ticker = None
                            return f"OK EQUITY={self.agent.broker.equity:.2f}"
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
    return {
        "status": "ok",
        "equity": agent.broker.equity if "agent" in globals() else STARTING_CASH,
    }


@app.post("/webhook")
async def webhook(p: TradePayload):
    if _global_server is None:
        raise HTTPException(status_code=503, detail="command server not ready")
    resp = _global_server.handle_command(f"{p.cmd} {p.ticker} {p.price}")
    return {"response": resp}


# -------------------- Boot --------------------
if __name__ == "__main__":
    print("[BOOT] Starting AutoTrader agent")
    agent = AutoTraderAgent()

    t = threading.Thread(target=agent.scan_loop, daemon=True)
    t.start()

    cmd_srv = CommandServer(agent=agent)
    cmd_srv.start()
    _global_server = cmd_srv

    post_discord(f"🚀 AutoTrader started | equity=${agent.broker.equity:.2f}")

    try:
        uvicorn.run(app, host="127.0.0.1", port=WEBHOOK_PORT)
    except OSError as e:
        print(f"[WEBHOOK ERR] Failed to bind 127.0.0.1:{WEBHOOK_PORT} -> {e}")
        while True:
            time.sleep(3600)
