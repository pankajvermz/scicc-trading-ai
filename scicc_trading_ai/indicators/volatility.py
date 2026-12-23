import numpy as np
import pandas as pd


def volatility_regime(df: pd.DataFrame, lookback=100) -> dict:
    """Classify current ATR% vs its own history (percentile rank)."""
    a = df["atr_pct"].dropna()
    if len(a) < 30:
        return {"regime": "unknown", "reason": "not enough history"}
    hist = a.iloc[-lookback:]
    pct = float((hist < hist.iloc[-1]).mean())
    regime = "high-volatility" if pct >= 0.8 else "low-volatility" if pct <= 0.2 else "normal-volatility"
    return {"regime": regime, "atr_pct": float(hist.iloc[-1]), "percentile": round(pct, 3)}


def volatility_forecast(df: pd.DataFrame, horizon=10, lam=0.94) -> dict:
    """EWMA (RiskMetrics) forward volatility per bar - a statistical baseline, not a guarantee."""
    r = np.log(df["close"] / df["close"].shift()).dropna()
    if len(r) < 30:
        return {"available": False}
    var = r.iloc[:20].var()
    for x in r.iloc[20:]:
        var = lam * var + (1 - lam) * x * x
    sd = float(np.sqrt(var))
    return {"available": True, "per_bar_pct": sd * 100, "horizon_bars": horizon, "horizon_pct": sd * np.sqrt(horizon) * 100, "method": "EWMA lambda=0.94"}
