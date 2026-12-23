"""Validate + dedupe TradingView alert payloads. Only fields present in the payload are stored; nothing is invented."""
import hashlib
import json
import time

REQUIRED = ["symbol", "timeframe"]
NUMERIC = ["open", "high", "low", "close", "volume", "rsi", "ema_20", "ema_50", "ema_200", "macd", "macd_signal", "vwap"]
TF_MAP = {"1": "1m", "5": "5m", "15": "15m", "30": "30m", "60": "1h", "240": "4h", "D": "1d", "1D": "1d", "W": "1w", "1W": "1w"}


def normalise(payload: dict) -> dict:
    miss = [k for k in REQUIRED if not payload.get(k)]
    if miss:
        raise ValueError(f"missing required fields: {miss}")
    out = {"exchange": str(payload.get("exchange", "")).upper(), "symbol": str(payload["symbol"]).upper().split(":")[-1], "alert_type": payload.get("alert_type", "")}
    tf = str(payload["timeframe"])
    out["timeframe"] = TF_MAP.get(tf, tf.lower())
    out["timestamp"] = payload.get("timestamp")
    for k in NUMERIC:
        if k in payload and payload[k] not in (None, ""):
            try:
                out[k] = float(payload[k])
            except (TypeError, ValueError):
                raise ValueError(f"field {k} is not numeric: {payload[k]!r}")
    out["received_at"] = int(time.time())
    return out


def dedup_key(p: dict) -> str:
    base = f"{p['exchange']}|{p['symbol']}|{p['timeframe']}|{p.get('timestamp')}|{p.get('alert_type')}"
    return hashlib.sha256(base.encode()).hexdigest()


def store_alert(con, payload: dict) -> dict:
    p = normalise(payload)
    key = dedup_key(p)
    cur = con.execute("INSERT OR IGNORE INTO alerts(dedup_key, received_at, payload) VALUES(?,?,?)", (key, p["received_at"], json.dumps(p)))
    con.commit()
    return {"stored": cur.rowcount == 1, "duplicate": cur.rowcount == 0, "alert": p}
