import sys, os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def make_df(n=800, tf_sec=3600, seed=1, drift=0.0003, vol=0.01, end=None, start_price=100.0):
    import time
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(r))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 3, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 3, n)))
    volu = rng.lognormal(5, 0.4, n)
    end = end or (int(time.time()) // tf_sec) * tf_sec
    ts = end - (n - 1 - np.arange(n)) * tf_sec
    return pd.DataFrame({"ts": ts.astype("int64"), "open": open_, "high": high, "low": low, "close": close, "volume": volu})


@pytest.fixture
def df():
    return make_df()
