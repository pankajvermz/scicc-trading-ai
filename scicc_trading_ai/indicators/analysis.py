"""Combine indicators into an explainable score. Observations are separated from interpretation."""
import numpy as np
import pandas as pd
from . import technical_analysis as ta
from . import market_structure as ms
from .volatility import volatility_regime, volatility_forecast


def _f(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def explainable_score(row: pd.Series) -> dict:
    """Weighted vote of available signals, -100..+100. Each component is listed so users see the evidence."""
    parts = []

    def vote(name, w, v, note):
        parts.append({"signal": name, "weight": w, "vote": v, "note": note})
    c = row["close"]
    for n, w in ((20, 8), (50, 8), (200, 8)):
        e = row.get(f"ema_{n}")
        if pd.notna(e):
            vote(f"price_vs_ema{n}", w, 1 if c > e else -1, f"close {'above' if c > e else 'below'} EMA{n} ({e:.4f})")
    if pd.notna(row.get("ema_20")) and pd.notna(row.get("ema_50")):
        vote("ema20_vs_ema50", 8, 1 if row["ema_20"] > row["ema_50"] else -1, "EMA20 vs EMA50 alignment")
    r = row.get("rsi")
    if pd.notna(r):
        v = 1 if 55 <= r < 70 else -1 if 30 < r <= 45 else 0.3 if r >= 70 else -0.3 if r <= 30 else 0
        vote("rsi", 10, v, f"RSI {r:.1f}" + (" (overbought)" if r >= 70 else " (oversold)" if r <= 30 else ""))
    if pd.notna(row.get("macd_hist")):
        vote("macd_hist", 14, 1 if row["macd_hist"] > 0 else -1, f"MACD histogram {row['macd_hist']:.4f}")
    if row.get("supertrend_dir", 0) != 0 and pd.notna(row.get("supertrend")):
        vote("supertrend", 14, row["supertrend_dir"], "Supertrend " + ("up" if row["supertrend_dir"] > 0 else "down"))
    if pd.notna(row.get("adx")) and pd.notna(row.get("plus_di")):
        strong = row["adx"] >= 25
        vote("adx_di", 8 if strong else 3, 1 if row["plus_di"] > row["minus_di"] else -1, f"ADX {row['adx']:.1f} ({'trending' if strong else 'weak trend'})")
    if pd.notna(row.get("vwap")):
        vote("vwap", 6, 1 if c > row["vwap"] else -1, "close vs VWAP")
    tot = sum(p["weight"] for p in parts)
    score = round(sum(p["weight"] * p["vote"] for p in parts) / tot * 100) if tot else None
    label = None if score is None else "strong bullish" if score >= 60 else "bullish" if score >= 20 else "neutral" if score > -20 else "bearish" if score > -60 else "strong bearish"
    return {"score": score, "label": label, "components": parts, "note": "Rule-based, uncalibrated score; not a probability."}


def analyze_frame(df: pd.DataFrame) -> dict:
    d = ta.add_all(df)
    last = d.iloc[-1]
    keys = ["close", "ema_9", "ema_20", "ema_50", "ema_100", "ema_200", "vwap", "supertrend", "supertrend_dir", "adx", "rsi", "macd", "macd_signal", "macd_hist", "stochrsi_k", "cci", "roc", "atr", "atr_pct", "bb_upper", "bb_lower", "bb_pct_b", "hist_vol", "obv", "rel_volume"]
    observed = {k: _f(last.get(k)) for k in keys}
    observed["volume_spike"] = bool(last.get("volume_spike", False))
    return {
        "observed": observed,
        "structure": ms.structure(d),
        "levels": ms.support_resistance(d),
        "liquidity": {**ms.equal_levels(d), "sweeps": ms.liquidity_sweeps(d)[-3:], "fair_value_gaps": ms.fair_value_gaps(d)},
        "volatility": {**volatility_regime(d), "forecast": volatility_forecast(d)},
        "interpretation": explainable_score(last),
        "candles_used": len(d),
        "_frame": d,
    }


def multi_timeframe(frames: dict) -> dict:
    out = {}
    for tf, df in frames.items():
        if df is None or len(df) < 60:
            out[tf] = {"available": False, "reason": "not enough candles"}
            continue
        a = analyze_frame(df)
        out[tf] = {"available": True, "score": a["interpretation"]["score"], "label": a["interpretation"]["label"], "structure": a["structure"]["label"]}
    labels = [v["label"] for v in out.values() if v.get("available")]
    bull = sum(1 for x in labels if "bullish" in x)
    bear = sum(1 for x in labels if "bearish" in x)
    out["_alignment"] = "bullish aligned" if labels and bull == len(labels) else "bearish aligned" if labels and bear == len(labels) else "mixed" if labels else "unknown"
    return out
