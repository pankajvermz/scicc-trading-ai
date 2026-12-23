import numpy as np
import pytest
from fastapi.testclient import TestClient
from conftest import make_df
from scicc_trading_ai.data import historical_data as hd
from scicc_trading_ai.data.exchange_connectors import SourceError
from scicc_trading_ai.intelligence.answer_generator import Assistant
from scicc_trading_ai.intelligence.market_reasoning import DataService
from scicc_trading_ai.intelligence.question_router import route
from scicc_trading_ai.api.endpoints import make_app

TFSEC = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
SEEDS = {"BTCUSDT": 1, "ETHUSDT": 2, "SOLUSDT": 3, "BNBUSDT": 4, "XRPUSDT": 5, "ADAUSDT": 6, "DOGEUSDT": 7, "AVAXUSDT": 8, "RELIANCE": 9}


def fake_fetch(sym, tf, limit=500, futures=False):
    if sym == "DEADUSDT":
        raise SourceError("all sources down")
    d = make_df(max(limit, 400), TFSEC[tf], seed=SEEDS.get(sym, 11))
    return d, {"exchange": "TESTX", "market": "spot", "source": "synthetic test feed", "fetched_at": 1}


@pytest.fixture
def asst(tmp_path):
    con = hd.connect(str(tmp_path / "a.db"))
    return Assistant(DataService(con, fetcher=fake_fetch))


def test_router():
    r = route("Analyse BTCUSDT on the 4-hour timeframe")
    assert r["intent"] == "analyse" and r["symbols"] == ["BTCUSDT"] and r["timeframe"] == "4h"
    assert route("Is RSI overbought on ETH?")["intent"] == "rsi"
    assert route("Compare BTC and ETH")["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert route("Find the strongest altcoins")["intent"] == "scan_strength"
    assert route("Backtest EMA cross on BTC")["strategy"] == "ema_cross"
    assert route("Analyse RELIANCE")["symbols"] == ["RELIANCE"]
    assert route("Which strategy performed better historically?")["intent"] == "backtest_compare"


def test_conversation_followups(asst):
    a1 = asst.ask("Analyse BTCUSDT", "s")
    assert "BTCUSDT 1h" in a1["answer"] and a1["intent"] == "analyse"
    a2 = asst.ask("What about the 4-hour timeframe?", "s")
    assert a2["context"] == {"symbols": ["BTCUSDT"], "timeframe": "4h"} and "BTCUSDT 4h" in a2["answer"]
    a3 = asst.ask("Compare with ETH", "s")
    assert set(a3["context"]["symbols"]) == {"BTCUSDT", "ETHUSDT"} and "correlation" in a3["answer"]
    a4 = asst.ask("Show the risk", "s")
    assert "risk" in a4["answer"].lower() and a4["intent"] == "risk"


def test_answers_use_db_values(asst):
    a = asst.ask("Is RSI overbought on BTCUSDT?", "x")
    rsi = a["evidence"]["rsi"]
    assert f"{rsi:,.1f}" in a["answer"]


def test_many_intents_do_not_crash(asst):
    qs = ["Explain the current MACD on BTCUSDT", "Identify major support and resistance on BTCUSDT", "Is this breakout confirmed on BTCUSDT?",
          "Which timeframe is bullish for BTCUSDT?", "What is the current market regime for BTCUSDT?", "Show coins with increasing volume",
          "Find unusual market activity", "Explain why the system generated this signal for BTCUSDT", "Compare current market conditions with historical examples for BTCUSDT",
          "Backtest EMA cross on BTCUSDT", "Which strategy performed better on BTCUSDT?", "What is happening in the market now?", "Find the strongest altcoins", "Analyse RELIANCE", "help"]
    for q in qs:
        r = asst.ask(q, "m" + q)
        assert r["answer"] and "Something failed" not in r["answer"], (q, r["answer"])


def test_unavailable_source_no_fabrication(asst):
    r = asst.ask("Analyse DEADUSDT", "d")
    assert "cannot analyse" in r["answer"] and "will not guess" in r["answer"]


def test_stale_data_fallback_is_flagged(tmp_path):
    con = hd.connect(str(tmp_path / "s.db"))
    svc = DataService(con, fetcher=fake_fetch)
    a = Assistant(svc)
    a.ask("Analyse BTCUSDT", "1")
    import time
    from scicc_trading_ai.data.data_validator import validate_candles
    def dead(*x, **k):
        raise SourceError("offline")
    svc.fetcher = dead
    r = a.ask("Analyse BTCUSDT", "1")
    assert "live fetch failed, using stored candles" in r["answer"]


def test_api_endpoints(asst, tmp_path, monkeypatch):
    import scicc_trading_ai.config as cfg
    monkeypatch.setattr(cfg, "API_KEY", "k")
    app = make_app(asst, hd.connect(str(tmp_path / "w.db")))
    c = TestClient(app)
    assert c.get("/health").json()["execution_enabled"] is False
    assert c.post("/chat", json={"message": "Analyse BTCUSDT"}).status_code == 401
    r = c.post("/chat", json={"message": "Analyse BTCUSDT"}, headers={"x-api-key": "k"})
    assert r.status_code == 200 and "BTCUSDT" in r.json()["answer"]
    w = {"exchange": "BINANCE", "symbol": "BTCUSDT", "timeframe": "60", "timestamp": "t1", "close": 1}
    assert c.post("/webhook/tradingview", json=w).json()["stored"] is True
    assert c.post("/webhook/tradingview", json=w).json()["duplicate"] is True
    assert c.post("/webhook/tradingview", json={"symbol": "X"}).status_code == 400
