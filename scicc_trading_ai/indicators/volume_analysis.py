import numpy as np
import pandas as pd


def volume_anomalies(df: pd.DataFrame, z=3.0, n=50) -> pd.DataFrame:
    """Rows whose volume or absolute return is a z-score outlier vs the trailing window."""
    d = df.copy()
    ret = d["close"].pct_change().abs()
    d["vol_z"] = (d["volume"] - d["volume"].rolling(n).mean()) / d["volume"].rolling(n).std(ddof=0).replace(0, np.nan)
    d["ret_z"] = (ret - ret.rolling(n).mean()) / ret.rolling(n).std(ddof=0).replace(0, np.nan)
    return d[(d["vol_z"].abs() > z) | (d["ret_z"].abs() > z)][["ts", "close", "volume", "vol_z", "ret_z"]]


def volume_profile(df: pd.DataFrame, bins=24, min_rows=100) -> dict:
    if len(df) < min_rows:
        return {"available": False, "reason": f"need >= {min_rows} candles"}
    cut = pd.cut(df["close"], bins)
    vp = df.groupby(cut, observed=True)["volume"].sum()
    poc = vp.idxmax()
    return {"available": True, "poc": float(poc.mid), "value_area_low": float(vp.nlargest(max(1, bins // 3)).index.map(lambda i: i.left).min()), "value_area_high": float(vp.nlargest(max(1, bins // 3)).index.map(lambda i: i.right).max())}
