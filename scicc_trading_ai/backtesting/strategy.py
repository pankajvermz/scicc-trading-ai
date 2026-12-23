"""Strategies return a signal series in {-1,0,1} computed from data up to and including bar t.
The engine executes at bar t+1 open, so there is no look-ahead."""
import numpy as np
import pandas as pd
from ..indicators import technical_analysis as ta


def ema_cross(df, fast=20, slow=50):
    f, s = ta.ema(df["close"], fast), ta.ema(df["close"], slow)
    sig = pd.Series(np.where(f > s, 1, -1), index=df.index)
    return sig.where(s.notna(), 0)


def rsi_reversion(df, lo=30, hi=70, exit_mid=50):
    r = ta.rsi(df["close"])
    sig = np.zeros(len(df))
    pos = 0
    for i, v in enumerate(r.values):
        if np.isnan(v):
            continue
        if pos == 0 and v < lo:
            pos = 1
        elif pos == 0 and v > hi:
            pos = -1
        elif pos == 1 and v >= exit_mid:
            pos = 0
        elif pos == -1 and v <= exit_mid:
            pos = 0
        sig[i] = pos
    return pd.Series(sig, index=df.index)


def macd_cross(df):
    _, _, h = ta.macd(df["close"])
    return pd.Series(np.where(h > 0, 1, -1), index=df.index).where(h.notna(), 0)


def supertrend_follow(df):
    _, d = ta.supertrend(df)
    return d.astype(int)


STRATEGIES = {"ema_cross": ema_cross, "rsi_reversion": rsi_reversion, "macd_cross": macd_cross, "supertrend": supertrend_follow}
