"""Public market-data connectors (no API keys). Every result carries source/exchange/market/timestamp."""
import time
import requests
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (compatible; SCICC/1.0)"}
BINANCE_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1w"}
BYBIT_INTERVALS = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "4h": "240", "1d": "D", "1w": "W"}
OKX_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1D", "1w": "1W"}
YF_INTERVALS = {"1m": ("1m", "5d"), "5m": ("5m", "1mo"), "15m": ("15m", "1mo"), "30m": ("30m", "1mo"), "1h": ("60m", "6mo"), "1d": ("1d", "5y"), "1w": ("1wk", "10y")}
COLS = ["ts", "open", "high", "low", "close", "volume"]


class SourceError(Exception):
    pass


def _get(url, params=None):
    try:
        r = requests.get(url, params=params, headers=UA, timeout=10)
    except requests.RequestException as e:
        raise SourceError(f"request failed: {e}")
    if r.status_code != 200:
        raise SourceError(f"HTTP {r.status_code} from {url.split('/')[2]}")
    return r.json()


def _frame(rows):
    df = pd.DataFrame(rows, columns=COLS).astype(float)
    df["ts"] = df["ts"].astype("int64")
    return df.sort_values("ts").reset_index(drop=True)


def binance_candles(symbol, tf, limit=500, futures=False):
    base = "https://fapi.binance.com/fapi/v1/klines" if futures else "https://api.binance.com/api/v3/klines"
    j = _get(base, {"symbol": symbol, "interval": BINANCE_INTERVALS[tf], "limit": limit})
    rows = [[k[0] // 1000, k[1], k[2], k[3], k[4], k[5]] for k in j]
    return _frame(rows), {"exchange": "binance", "market": "futures" if futures else "spot", "source": "binance public REST"}


def bybit_candles(symbol, tf, limit=500, futures=False):
    j = _get("https://api.bybit.com/v5/market/kline", {"category": "linear" if futures else "spot", "symbol": symbol, "interval": BYBIT_INTERVALS[tf], "limit": min(limit, 1000)})
    if j.get("retCode") != 0:
        raise SourceError(f"bybit: {j.get('retMsg')}")
    rows = [[int(k[0]) // 1000, k[1], k[2], k[3], k[4], k[5]] for k in j["result"]["list"]]
    return _frame(rows), {"exchange": "bybit", "market": "futures" if futures else "spot", "source": "bybit public REST"}


def okx_candles(symbol, tf, limit=300, futures=False):
    quote = "USDT"
    base = symbol[:-len(quote)] if symbol.endswith(quote) else symbol[:-3]
    q = symbol[len(base):]
    inst = f"{base}-{q}-SWAP" if futures else f"{base}-{q}"
    j = _get("https://www.okx.com/api/v5/market/candles", {"instId": inst, "bar": OKX_INTERVALS[tf], "limit": min(limit, 300)})
    if j.get("code") != "0":
        raise SourceError(f"okx: {j.get('msg')}")
    rows = [[int(k[0]) // 1000, k[1], k[2], k[3], k[4], k[5]] for k in j["data"]]
    return _frame(rows), {"exchange": "okx", "market": "futures" if futures else "spot", "source": "okx public REST"}


def yahoo_candles(symbol, tf):
    """Indian NSE equities (and indices) via Yahoo's unofficial chart endpoint. Delayed; not a licensed feed."""
    interval, rng = YF_INTERVALS[tf]
    ysym = symbol if symbol.startswith("^") or "." in symbol else symbol + ".NS"
    j = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}", {"interval": interval, "range": rng})
    res = (j.get("chart") or {}).get("result")
    if not res or not res[0].get("timestamp"):
        raise SourceError(f"yahoo: no data for {ysym}")
    r = res[0]
    q = r["indicators"]["quote"][0]
    rows = [[t, q["open"][i], q["high"][i], q["low"][i], q["close"][i], q["volume"][i] or 0] for i, t in enumerate(r["timestamp"]) if q["close"][i] is not None and q["open"][i] is not None]
    return _frame(rows), {"exchange": "NSE", "market": "equity", "source": "yahoo finance (unofficial, delayed)"}


CRYPTO_ADAPTERS = [binance_candles, bybit_candles, okx_candles]


def is_crypto(symbol: str) -> bool:
    s = symbol.upper()
    return s.endswith(("USDT", "USDC", "BUSD", "BTC", "ETH", "PERP")) and len(s) > 4


def fetch_candles(symbol, tf, limit=500, futures=False):
    """Try adapters in order; return (df, meta) or raise SourceError listing every failure."""
    errors = []
    if is_crypto(symbol):
        for fn in CRYPTO_ADAPTERS:
            try:
                df, meta = fn(symbol, tf, limit, futures)
                meta["fetched_at"] = int(time.time())
                return df, meta
            except SourceError as e:
                errors.append(f"{fn.__name__}: {e}")
            except KeyError as e:
                errors.append(f"{fn.__name__}: unsupported timeframe {e}")
    else:
        try:
            df, meta = yahoo_candles(symbol, tf)
            meta["fetched_at"] = int(time.time())
            return df, meta
        except (SourceError, KeyError) as e:
            errors.append(f"yahoo_candles: {e}")
    raise SourceError("; ".join(errors))


def binance_extras(symbol):
    """Order book, funding, open interest, mark/index price (futures public endpoints). Fields that fail are omitted, never invented."""
    out = {}
    try:
        ob = _get("https://api.binance.com/api/v3/depth", {"symbol": symbol, "limit": 20})
        bid, ask = float(ob["bids"][0][0]), float(ob["asks"][0][0])
        out.update({"bid": bid, "ask": ask, "spread": ask - bid, "spread_pct": (ask - bid) / ask * 100, "market": "spot"})
    except Exception as e:
        out["orderbook_error"] = str(e)
    try:
        p = _get("https://fapi.binance.com/fapi/v1/premiumIndex", {"symbol": symbol})
        out.update({"mark_price": float(p["markPrice"]), "index_price": float(p["indexPrice"]), "funding_rate": float(p["lastFundingRate"]), "futures_market": True})
        oi = _get("https://fapi.binance.com/fapi/v1/openInterest", {"symbol": symbol})
        out["open_interest"] = float(oi["openInterest"])
    except Exception as e:
        out["futures_error"] = str(e)
    return out
