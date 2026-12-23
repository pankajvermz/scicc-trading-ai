"""Pure pandas/numpy indicators. Input columns: ts, open, high, low, close, volume."""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    """EMA seeded with the SMA of the first n values (TA-Lib convention)."""
    s = pd.Series(s, dtype=float)
    out = pd.Series(np.nan, index=s.index)
    if len(s) < n:
        return out
    k = 2 / (n + 1)
    v = s.iloc[:n].mean()
    out.iloc[n - 1] = v
    vals = s.to_numpy()
    for i in range(n, len(s)):
        v = vals[i] * k + v * (1 - k)
        out.iloc[i] = v
    return out


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0).where(up.notna())


def macd(close, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = line.ewm(span=sig, adjust=False, min_periods=sig).mean()
    return line, signal, line - signal


def true_range(df):
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def bollinger(close, n=20, k=2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std(ddof=0)
    return mid + k * sd, mid, mid - k * sd


def keltner(df, n=20, mult=2.0):
    mid = ema(df["close"], n)
    a = atr(df, n)
    return mid + mult * a, mid, mid - mult * a


def vwap(df, window=None):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    if window:
        return pv.rolling(window).sum() / df["volume"].rolling(window).sum()
    return pv.cumsum() / df["volume"].cumsum()


def obv(df):
    return (np.sign(df["close"].diff().fillna(0)) * df["volume"]).cumsum()


def adx(df, n=14):
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(), pdi, mdi


def stoch_rsi(close, n=14, k=3, d=3):
    r = rsi(close, n)
    lo, hi = r.rolling(n).min(), r.rolling(n).max()
    st = (r - lo) / (hi - lo).replace(0, np.nan)
    kk = st.rolling(k).mean() * 100
    return kk, kk.rolling(d).mean()


def cci(df, n=20):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    ma = tp.rolling(n).mean()
    md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - ma) / (0.015 * md)


def supertrend(df, n=10, mult=3.0):
    a = atr(df, n).values
    hl2 = ((df["high"] + df["low"]) / 2).values
    close = df["close"].values
    m = len(df)
    fu, fl = np.full(m, np.nan), np.full(m, np.nan)
    direction = np.zeros(m)
    line = np.full(m, np.nan)
    for i in range(m):
        if np.isnan(a[i]):
            continue
        bu, bl = hl2[i] + mult * a[i], hl2[i] - mult * a[i]
        if np.isnan(fu[i - 1]) if i else True:
            fu[i], fl[i] = bu, bl
            direction[i] = 1 if close[i] >= hl2[i] else -1
        else:
            fu[i] = bu if (bu < fu[i - 1] or close[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = bl if (bl > fl[i - 1] or close[i - 1] < fl[i - 1]) else fl[i - 1]
            direction[i] = direction[i - 1]
            if direction[i] == 1 and close[i] < fl[i]:
                direction[i] = -1
            elif direction[i] == -1 and close[i] > fu[i]:
                direction[i] = 1
        line[i] = fl[i] if direction[i] == 1 else fu[i]
    return pd.Series(line, index=df.index), pd.Series(direction, index=df.index)


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with every supported indicator column. NaN means 'not enough history', never filled."""
    d = df.copy()
    c = d["close"]
    for n in (9, 20, 50, 100, 200):
        d[f"ema_{n}"] = ema(c, n)
    d["sma_20"], d["sma_50"] = sma(c, 20), sma(c, 50)
    d["vwap"] = vwap(d)
    d["supertrend"], d["supertrend_dir"] = supertrend(d)
    d["adx"], d["plus_di"], d["minus_di"] = adx(d)
    d["rsi"] = rsi(c)
    d["macd"], d["macd_signal"], d["macd_hist"] = macd(c)
    d["stochrsi_k"], d["stochrsi_d"] = stoch_rsi(c)
    d["cci"] = cci(d)
    d["roc"] = c.pct_change(10) * 100
    d["momentum"] = c.diff(10)
    d["atr"] = atr(d)
    d["atr_pct"] = d["atr"] / c * 100
    d["bb_upper"], d["bb_mid"], d["bb_lower"] = bollinger(c)
    d["bb_pct_b"] = (c - d["bb_lower"]) / (d["bb_upper"] - d["bb_lower"]).replace(0, np.nan)
    d["kc_upper"], d["kc_mid"], d["kc_lower"] = keltner(d)
    d["hist_vol"] = np.log(c / c.shift()).rolling(20).std(ddof=0) * np.sqrt(365) * 100
    d["obv"] = obv(d)
    d["vol_sma_20"] = sma(d["volume"], 20)
    d["rel_volume"] = d["volume"] / d["vol_sma_20"].replace(0, np.nan)
    d["volume_spike"] = d["rel_volume"] > 2.0
    return d
