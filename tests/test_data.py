import time
import sqlite3
import pandas as pd
import pytest
from conftest import make_df
from scicc_trading_ai.data.data_validator import clean_candles, validate_candles
from scicc_trading_ai.data import historical_data as hd
from scicc_trading_ai.data.tradingview_webhook import normalise, store_alert
from scicc_trading_ai.data.exchange_connectors import SourceError, is_crypto, fetch_candles


def test_validator_ok():
    assert validate_candles(make_df(100), "1h")["ok"]


def test_validator_detects_dups_gaps_stale():
    d = make_df(100)
    d2 = d.drop(index=[40, 41]).copy()
    d2 = pd.concat([d2, d2.iloc[[10]]], ignore_index=True)
    q = validate_candles(d2, "1h")
    assert q["missing"] == 2 and q["duplicates"] == 1 and not q["ok"]
    old = make_df(100, end=int(time.time()) - 86400 * 3)
    assert validate_candles(old, "1h")["stale"]
    assert validate_candles(d.iloc[0:0], "1h")["status"] == "empty"


def test_clean_and_persist(tmp_path):
    con = hd.connect(str(tmp_path / "t.db"))
    d = make_df(50)
    d = pd.concat([d, d.iloc[[5]]], ignore_index=True)
    meta = {"exchange": "x", "market": "spot", "source": "t", "fetched_at": 1}
    assert hd.save_candles(con, "AAAUSDT", "1h", d, meta) == 50
    hd.save_candles(con, "AAAUSDT", "1h", d, meta)  # idempotent upsert, history preserved
    assert len(hd.load_candles(con, "AAAUSDT", "1h", 1000)) == 50


def test_tv_webhook_dedup_and_no_invention(tmp_path):
    con = hd.connect(str(tmp_path / "t.db"))
    p = {"exchange": "BINANCE", "symbol": "BINANCE:BTCUSDT", "timeframe": "60", "timestamp": "2026-01-01T00:00:00Z", "close": "100.5", "rsi": 55, "alert_type": "rsi_cross"}
    r1 = store_alert(con, dict(p))
    r2 = store_alert(con, dict(p))
    assert r1["stored"] and r2["duplicate"]
    a = r1["alert"]
    assert a["symbol"] == "BTCUSDT" and a["timeframe"] == "1h" and a["close"] == 100.5 and "macd" not in a and "ema_200" not in a
    with pytest.raises(ValueError):
        normalise({"symbol": "X"})
    with pytest.raises(ValueError):
        normalise({"symbol": "X", "timeframe": "5", "close": "abc"})


def test_all_sources_down_raises_clear_error(monkeypatch):
    import scicc_trading_ai.data.exchange_connectors as ec
    def boom(*a, **k):
        raise SourceError("down")
    monkeypatch.setattr(ec, "CRYPTO_ADAPTERS", [boom, boom])
    with pytest.raises(SourceError):
        ec.fetch_candles("BTCUSDT", "1h")
    assert is_crypto("BTCUSDT") and not is_crypto("RELIANCE")
