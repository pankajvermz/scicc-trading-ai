import numpy as np
import pandas as pd


def correlation_matrix(closes: dict) -> pd.DataFrame:
    df = pd.DataFrame({k: v.reset_index(drop=True) for k, v in closes.items()})
    return df.pct_change().dropna().corr()


def concentration(weights: dict) -> dict:
    tot = sum(weights.values())
    w = np.array([v / tot for v in weights.values()])
    return {"hhi": float((w ** 2).sum()), "largest_pct": float(w.max() * 100), "effective_positions": float(1 / (w ** 2).sum())}


def var_historical(returns: pd.Series, level=0.95):
    r = returns.dropna()
    return float(-np.percentile(r, (1 - level) * 100)) if len(r) > 30 else None


def risk_snapshot(analysis: dict, equity=10000.0, risk_pct=1.0) -> dict:
    o = analysis["observed"]
    entry, atr_ = o["close"], o["atr"]
    if atr_ is None:
        return {"available": False, "reason": "ATR needs more history"}
    from .position_sizing import atr_stop, position_size
    out = {"available": True, "atr_pct": o["atr_pct"], "example_equity": equity, "risk_pct": risk_pct}
    for side in ("long", "short"):
        stop = atr_stop(entry, atr_, side)
        out[side] = {"entry": entry, "stop_2atr": stop, **position_size(equity, risk_pct, entry, stop), "target_2R": entry + (entry - stop) * 2}
    out["note"] = "Illustrative sizing from ATR. Not advice; trade execution is disabled."
    return out
