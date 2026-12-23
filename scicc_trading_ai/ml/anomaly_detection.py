import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from ..indicators.volume_analysis import volume_anomalies


def detect(df: pd.DataFrame, contamination=0.02) -> dict:
    """Statistical z-score anomalies + IsolationForest on (return, range, volume ratio). Fit only on past rows."""
    stat = volume_anomalies(df)
    X = pd.DataFrame({"ret": df["close"].pct_change(), "rng": (df["high"] - df["low"]) / df["close"], "vol": np.log1p(df["volume"])}).dropna()
    res = {"statistical": stat.tail(5).to_dict("records"), "latest_is_statistical_anomaly": bool(len(stat) and stat["ts"].iloc[-1] == df["ts"].iloc[-1])}
    if len(X) >= 100:
        train = X.iloc[:-1]
        m = IsolationForest(contamination=contamination, random_state=7).fit(train)
        res["latest_isolation_forest_anomaly"] = bool(m.predict(X.iloc[[-1]])[0] == -1)
    else:
        res["latest_isolation_forest_anomaly"] = None
    return res
