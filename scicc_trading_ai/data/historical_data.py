"""SQLite persistence (swap for Postgres/TimescaleDB in production via the same repository API)."""
import sqlite3
import pandas as pd
from ..config import DB_PATH
from .data_validator import clean_candles, validate_candles
from .exchange_connectors import fetch_candles

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles(
  symbol TEXT NOT NULL, exchange TEXT NOT NULL, market TEXT NOT NULL, timeframe TEXT NOT NULL,
  ts INTEGER NOT NULL, open REAL, high REAL, low REAL, close REAL, volume REAL, source TEXT, fetched_at INTEGER,
  PRIMARY KEY(symbol, exchange, market, timeframe, ts));
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, dedup_key TEXT UNIQUE, received_at INTEGER, payload TEXT);
CREATE TABLE IF NOT EXISTS model_runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, version TEXT, trained_at INTEGER, metrics TEXT);
"""


def connect(path=None):
    con = sqlite3.connect(path or DB_PATH, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


def save_candles(con, symbol, tf, df, meta):
    df = clean_candles(df)
    rows = [(symbol, meta["exchange"], meta["market"], tf, int(r.ts), r.open, r.high, r.low, r.close, r.volume, meta["source"], meta.get("fetched_at")) for r in df.itertuples()]
    con.executemany("INSERT OR REPLACE INTO candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def load_candles(con, symbol, tf, limit=1000):
    df = pd.read_sql_query("SELECT ts,open,high,low,close,volume FROM candles WHERE symbol=? AND timeframe=? ORDER BY ts DESC LIMIT ?", con, params=(symbol, tf, limit))
    return df.sort_values("ts").reset_index(drop=True)


def update_symbol(con, symbol, tf, limit=500, futures=False):
    """Incremental update: fetch latest candles, upsert, return validation report of what is now stored."""
    df, meta = fetch_candles(symbol, tf, limit, futures)
    n = save_candles(con, symbol, tf, df, meta)
    stored = load_candles(con, symbol, tf, 5000)
    return {"saved": n, "meta": meta, "quality": validate_candles(stored, tf)}
