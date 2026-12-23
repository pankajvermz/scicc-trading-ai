"""Candle quality checks. Never silently accept incomplete data."""
import time
import pandas as pd
from ..config import TF_SECONDS


def validate_candles(df: pd.DataFrame, timeframe: str, now: float | None = None) -> dict:
    issues = []
    if df is None or df.empty:
        return {"ok": False, "status": "empty", "issues": ["no candles"], "stale": True, "missing": 0, "duplicates": 0}
    step = TF_SECONDS[timeframe]
    ts = df["ts"].astype("int64")
    dups = int(ts.duplicated().sum())
    if dups:
        issues.append(f"{dups} duplicate candles")
    s = ts.drop_duplicates().sort_values()
    gaps = s.diff().dropna()
    missing = int(((gaps // step) - 1).clip(lower=0).sum())
    if missing:
        issues.append(f"{missing} missing candles")
    bad = df[(df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1)) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)]
    if len(bad):
        issues.append(f"{len(bad)} abnormal candles")
    now = now or time.time()
    age = now - int(s.iloc[-1])
    stale = age > step * 3
    if stale:
        issues.append(f"latest candle is {int(age)}s old (stale)")
    status = "ok" if not issues else ("stale" if stale and len(issues) == 1 else "degraded")
    return {"ok": not issues, "status": status, "issues": issues, "stale": stale, "missing": missing, "duplicates": dups, "last_ts": int(s.iloc[-1]), "age_seconds": int(age)}


def clean_candles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="ts", keep="last").sort_values("ts").reset_index(drop=True)
    return df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
