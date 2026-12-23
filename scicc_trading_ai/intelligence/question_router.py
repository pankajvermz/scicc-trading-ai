"""Rule-based question classification + entity extraction (symbols, timeframes, strategies)."""
import re

ALIASES = {"BTC": "BTCUSDT", "BITCOIN": "BTCUSDT", "ETH": "ETHUSDT", "ETHEREUM": "ETHUSDT", "SOL": "SOLUSDT", "SOLANA": "SOLUSDT", "BNB": "BNBUSDT", "XRP": "XRPUSDT", "ADA": "ADAUSDT", "DOGE": "DOGEUSDT", "AVAX": "AVAXUSDT", "NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
STOCKS = {"RELIANCE", "TCS", "HDFCBANK", "INFY", "SBIN", "ICICIBANK", "ITC", "LT", "WIPRO", "AXISBANK", "KOTAKBANK", "BHARTIARTL", "MARUTI", "TATAMOTORS", "TATASTEEL", "ADANIENT", "HINDUNILVR", "SUNPHARMA"}
TF_WORDS = {"1m": "1m", "1 minute": "1m", "5m": "5m", "5 minute": "5m", "15m": "15m", "15 minute": "15m", "30m": "30m", "1h": "1h", "1 hour": "1h", "hourly": "1h", "4h": "4h", "4 hour": "4h", "4-hour": "4h", "1d": "1d", "daily": "1d", "day": "1d", "1w": "1w", "weekly": "1w"}
STRATS = {"ema": "ema_cross", "rsi": "rsi_reversion", "macd": "macd_cross", "supertrend": "supertrend"}
STOP = {"THE", "AND", "FOR", "WHAT", "IS", "ARE", "RSI", "MACD", "EMA", "ATR", "ADX", "VWAP", "NOW", "WITH", "ABOUT", "SHOW", "FIND", "HOW", "WHY", "BUY", "SELL", "ANY", "ALL", "CAN", "YOU", "THIS", "THAT", "WHICH", "COINS", "COIN", "STOCK", "STOCKS", "MARKET", "RISK", "DAY", "HOUR", "WEEK", "BEST", "TOP", "TREND", "TIME", "SIGNAL", "SUPPORT", "VOLUME", "PRICE", "SIDEWAYS", "TELL", "GIVE", "ME", "MY", "ON", "IN", "OF", "TO", "A", "AN", "IT", "BACKTEST", "STRATEGY", "COMPARE", "ANALYSE", "ANALYZE", "CHECK", "EXPLAIN", "IDENTIFY", "UNUSUAL", "BREAKOUT", "REGIME"}

INTENTS = [
    ("help", r"\b(help|what can you do|commands)\b"),
    ("backtest_compare", r"which strategy|strategies.*(better|best)|compare.*strateg"),
    ("backtest", r"backtest|back-test|back test"),
    ("explain_signal", r"why .*(signal|alert)|explain .*(signal|alert)|evidence"),
    ("history_compare", r"historical (example|analog)|similar (conditions|setups?)|compare .*(current|now).*(histor|past)"),
    ("anomaly", r"unusual|anomal|abnormal|strange|spike"),
    ("scan_volume", r"increasing volume|volume (increase|surge|rising)|high volume"),
    ("scan_strength", r"strongest|best (coins|altcoins|stocks)|top (coins|altcoins|stocks)|bullish momentum|which (coins|stocks).*(bullish|strong)|rank"),
    ("compare", r"\bcompare\b|\bvs\.?\b|versus|compared (to|with)|with (btc|eth|sol|bnb|xrp|ada|doge|avax)\b"),
    ("rsi", r"\brsi\b|overbought|oversold"),
    ("macd", r"\bmacd\b"),
    ("levels", r"support|resistance|\blevels?\b"),
    ("breakout", r"breakout|breakdown|break out|confirmed"),
    ("regime", r"regime|sideways or|market (state|condition)"),
    ("timeframes", r"which (timeframe|tf)|timeframes?.*(bullish|bearish)|multi.?timeframe"),
    ("risk", r"\brisk\b|position size|stop.?loss|drawdown exposure"),
    ("overview", r"what.*(happening|going on).*market|market (overview|summary|now)"),
    ("analyse", r"analy[sz]e|analysis|outlook|view on|how is|what about|how about|check|look at|full"),
]


def extract_symbols(text: str):
    out = []
    up = text.upper()
    for m in re.finditer(r"\^?[A-Z][A-Z0-9]{1,14}", up):
        w = m.group(0)
        if w in STOP:
            continue
        if w in ALIASES:
            w = ALIASES[w]
        elif w in STOCKS or (w.endswith(("USDT", "USDC")) and len(w) > 4):
            pass
        elif w.startswith("^"):
            pass
        else:
            continue
        if w not in out:
            out.append(w)
    return out


def extract_timeframe(text: str):
    t = text.lower()
    for k in sorted(TF_WORDS, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", t):
            return TF_WORDS[k]
    return None


def extract_strategy(text: str):
    t = text.lower()
    for k, v in STRATS.items():
        if re.search(r"\b" + k + r"\b", t):
            return v
    return None


def route(text: str) -> dict:
    t = text.lower().strip()
    intent = "unknown"
    for name, pat in INTENTS:
        if re.search(pat, t):
            intent = name
            break
    syms = extract_symbols(text)
    tf = extract_timeframe(text)
    if intent == "unknown" and (syms or tf):
        intent = "analyse"
    return {"intent": intent, "symbols": syms, "timeframe": tf, "strategy": extract_strategy(text), "is_stock_question": bool(re.search(r"\bstocks?\b|\bnse\b|\bnifty\b|\bindian\b", t))}
