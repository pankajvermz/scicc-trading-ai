"""Swing structure, BOS/CHoCH, S/R, equal highs/lows, sweeps, fair value gaps. Observations are calculated, not predictions."""
import numpy as np
import pandas as pd


def swings(df: pd.DataFrame, w=3):
    """Confirmed fractal swings (need w candles on each side, so the last w candles never have swings)."""
    h, l = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(w, len(df) - w):
        if h[i] == h[i - w:i + w + 1].max() and (h[i - w:i] < h[i]).all():
            sh.append((i, float(h[i])))
        if l[i] == l[i - w:i + w + 1].min() and (l[i - w:i] > l[i]).all():
            sl.append((i, float(l[i])))
    return sh, sl


def structure(df: pd.DataFrame, w=3) -> dict:
    sh, sl = swings(df, w)
    out = {"swing_highs": sh[-5:], "swing_lows": sl[-5:], "label": "insufficient swings", "bos": None, "choch": None}
    if len(sh) < 2 or len(sl) < 2:
        return out
    hh, hl = sh[-1][1] > sh[-2][1], sl[-1][1] > sl[-2][1]
    lh, ll = sh[-1][1] < sh[-2][1], sl[-1][1] < sl[-2][1]
    out["higher_high"], out["higher_low"], out["lower_high"], out["lower_low"] = hh, hl, lh, ll
    out["label"] = "uptrend (HH+HL)" if hh and hl else "downtrend (LH+LL)" if lh and ll else "range/transition"
    close = float(df["close"].iloc[-1])
    if close > sh[-1][1]:
        out["bos"] = {"type": "bullish", "level": sh[-1][1]}
        if ll or lh:
            out["choch"] = {"type": "bullish", "level": sh[-1][1], "note": "close above last swing high after bearish structure"}
    elif close < sl[-1][1]:
        out["bos"] = {"type": "bearish", "level": sl[-1][1]}
        if hh or hl:
            out["choch"] = {"type": "bearish", "level": sl[-1][1], "note": "close below last swing low after bullish structure"}
    return out


def support_resistance(df: pd.DataFrame, w=3, tol_pct=0.5, top=3) -> dict:
    sh, sl = swings(df, w)
    price = float(df["close"].iloc[-1])

    def cluster(levels):
        levels = sorted(levels)
        groups = []
        for x in levels:
            if groups and abs(x - np.mean(groups[-1])) / np.mean(groups[-1]) * 100 <= tol_pct:
                groups[-1].append(x)
            else:
                groups.append([x])
        return [(float(np.mean(g)), len(g)) for g in groups]
    zones = cluster([p for _, p in sh] + [p for _, p in sl])
    sup = sorted([z for z in zones if z[0] < price], key=lambda z: -z[0])[:top]
    res = sorted([z for z in zones if z[0] > price], key=lambda z: z[0])[:top]
    return {"price": price, "support": [{"level": a, "touches": b} for a, b in sup], "resistance": [{"level": a, "touches": b} for a, b in res]}


def equal_levels(df: pd.DataFrame, w=3, tol_pct=0.1) -> dict:
    sh, sl = swings(df, w)

    def eq(pts):
        out = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if abs(pts[i][1] - pts[j][1]) / pts[i][1] * 100 <= tol_pct:
                    out.append((pts[i][1] + pts[j][1]) / 2)
        return sorted(set(round(x, 8) for x in out))[-3:]
    return {"equal_highs": eq(sh), "equal_lows": eq(sl)}


def liquidity_sweeps(df: pd.DataFrame, w=3, lookback=60) -> list:
    """Wick beyond a prior swing extreme that closes back inside it (stop-hunt-like pattern)."""
    sh, sl = swings(df.iloc[:-1], w)
    res = []
    for i in range(max(1, len(df) - lookback), len(df)):
        r = df.iloc[i]
        prior_h = [p for idx, p in sh if idx < i - w]
        prior_l = [p for idx, p in sl if idx < i - w]
        if prior_h and r["high"] > prior_h[-1] and r["close"] < prior_h[-1]:
            res.append({"index": i, "ts": int(r["ts"]), "type": "buy-side sweep", "level": prior_h[-1]})
        if prior_l and r["low"] < prior_l[-1] and r["close"] > prior_l[-1]:
            res.append({"index": i, "ts": int(r["ts"]), "type": "sell-side sweep", "level": prior_l[-1]})
    return res


def fair_value_gaps(df: pd.DataFrame, lookback=100) -> list:
    out = []
    start = max(2, len(df) - lookback)
    for i in range(start, len(df)):
        a, c = df.iloc[i - 2], df.iloc[i]
        if c["low"] > a["high"]:
            out.append({"index": i, "ts": int(c["ts"]), "type": "bullish", "low": float(a["high"]), "high": float(c["low"])})
        elif c["high"] < a["low"]:
            out.append({"index": i, "ts": int(c["ts"]), "type": "bearish", "low": float(c["high"]), "high": float(a["low"])})
    price = float(df["close"].iloc[-1])
    for g in out:  # mark filled gaps
        after = df.iloc[g["index"] + 1:]
        g["filled"] = bool(len(after) and ((after["low"] <= g["low"]).any() if g["type"] == "bullish" else (after["high"] >= g["high"]).any()))
    return [g for g in out if not g["filled"]][-5:]
