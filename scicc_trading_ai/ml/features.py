import numpy as np
import pandas as pd
from ..indicators import technical_analysis as ta

FEATURES = ["ret_1", "ret_5", "ret_20", "rsi", "macd_hist_n", "adx", "atr_pct", "bb_pct_b", "rel_volume", "dist_ema50", "dist_ema200", "ema20_50", "hist_vol"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = ta.add_all(df)
    c = d["close"]
    d["ret_1"], d["ret_5"], d["ret_20"] = c.pct_change(), c.pct_change(5), c.pct_change(20)
    d["macd_hist_n"] = d["macd_hist"] / c
    d["dist_ema50"] = c / d["ema_50"] - 1
    d["dist_ema200"] = c / d["ema_200"] - 1
    d["ema20_50"] = d["ema_20"] / d["ema_50"] - 1
    return d


def forward_labels(close: pd.Series, horizon=12, thr=0.6):
    """Label by FUTURE return in ATR-free pct terms. Used only as targets; last `horizon` rows are NaN (unknown future)."""
    fwd = close.shift(-horizon) / close - 1
    thr = thr / 100 * np.sqrt(horizon)
    lab = pd.Series(np.where(fwd > 2 * thr, "strong_bullish", np.where(fwd > thr, "bullish", np.where(fwd < -2 * thr, "strong_bearish", np.where(fwd < -thr, "bearish", "sideways")))), index=close.index)
    return lab.where(fwd.notna())
