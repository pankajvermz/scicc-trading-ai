import numpy as np
import pandas as pd
from conftest import make_df
from scicc_trading_ai.indicators import technical_analysis as ta
from scicc_trading_ai.indicators import market_structure as ms
from scicc_trading_ai.indicators.analysis import analyze_frame, multi_timeframe


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 100, dtype=float))
    assert ta.rsi(up).iloc[-1] == 100
    assert ta.rsi(up[::-1].reset_index(drop=True)).iloc[-1] < 1
    r = ta.rsi(make_df()["close"]).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_ema_matches_manual():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    e = ta.ema(s, 3)
    k = 2 / 4
    ref = (1 + 2 + 3) / 3
    for x in s[3:]:
        ref = x * k + ref * (1 - k)
    assert abs(e.iloc[-1] - ref) < 1e-9 and np.isnan(e.iloc[1])


def test_macd_identity_and_bollinger(df):
    m, s, h = ta.macd(df["close"])
    assert np.allclose((m - s).dropna(), h.dropna())
    u, mid, l = ta.bollinger(df["close"])
    assert (u.dropna() >= mid.dropna()).all() and (mid.dropna() >= l.dropna()).all()


def test_atr_adx_supertrend(df):
    assert (ta.atr(df).dropna() > 0).all()
    a, p, m = ta.adx(df)
    assert a.dropna().between(0, 100).all()
    line, d = ta.supertrend(df)
    assert set(d.unique()) <= {-1.0, 0.0, 1.0}
    up = make_df(300, drift=0.01, vol=0.002)
    assert ta.supertrend(up)[1].iloc[-1] == 1


def test_vwap_obv_volume(df):
    d = ta.add_all(df)
    assert d["vwap"].iloc[-1] > 0 and not d["obv"].isna().all()
    for col in ["ema_9", "ema_20", "ema_50", "ema_100", "ema_200", "stochrsi_k", "cci", "roc", "momentum", "kc_upper", "hist_vol", "rel_volume", "atr_pct"]:
        assert col in d and pd.notna(d[col].iloc[-1]), col


def test_no_lookahead_in_indicators(df):
    full = ta.add_all(df)
    part = ta.add_all(df.iloc[:500])
    for col in ["rsi", "ema_50", "macd_hist", "atr", "adx", "supertrend_dir"]:
        assert np.isclose(full[col].iloc[499], part[col].iloc[499], equal_nan=True), col


def test_market_structure_uptrend_and_levels():
    up = make_df(400, drift=0.004, vol=0.006, seed=3)
    st = ms.structure(up)
    assert "label" in st
    lv = ms.support_resistance(up)
    for s in lv["support"]:
        assert s["level"] < lv["price"]
    for r in lv["resistance"]:
        assert r["level"] > lv["price"]


def test_fvg_and_sweep_synthetic():
    rows = [(i, 10, 11, 9, 10, 1) for i in range(10)]
    rows += [(10, 10, 11, 9.5, 10.8, 1), (11, 10.8, 13, 10.7, 12.9, 1), (12, 12.9, 14, 12.5, 13.8, 1)]
    d = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    g = ms.fair_value_gaps(d)
    assert any(x["type"] == "bullish" for x in g)


def test_analysis_structure_and_score(df):
    a = analyze_frame(df)
    assert -100 <= a["interpretation"]["score"] <= 100
    assert a["interpretation"]["components"] and a["observed"]["rsi"] is not None
    m = multi_timeframe({"1h": df, "4h": make_df(30), "1d": None})
    assert m["4h"]["available"] is False and m["_alignment"] in ("bullish aligned", "bearish aligned", "mixed", "unknown")
