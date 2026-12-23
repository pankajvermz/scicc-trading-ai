import numpy as np
import pandas as pd
from conftest import make_df
from scicc_trading_ai.ml import regime_classifier as rc
from scicc_trading_ai.ml.features import FEATURES, build_features, forward_labels
from scicc_trading_ai.ml.anomaly_detection import detect
from scicc_trading_ai.indicators.technical_analysis import add_all


def test_labels_use_future_only_as_target_and_tail_is_unlabelled(df):
    y = forward_labels(df["close"], 12)
    assert y.iloc[-12:].isna().all() and y.iloc[:-12].notna().all()


def test_features_do_not_depend_on_future(df):
    a = build_features(df)[FEATURES]
    b = build_features(df.iloc[:600])[FEATURES]
    pd.testing.assert_series_equal(a.iloc[599], b.iloc[599], check_names=False)


def test_train_walk_forward_reports_baseline(df):
    out = rc.train(df)
    assert out["trained"]
    v = out["meta"]["validation"]
    assert "baseline_acc" in v and "mean_acc" in v and isinstance(out["deployable"], bool)
    # folds are chronological: train_end strictly increasing
    ends = [f["train_end"] for f in out["meta"]["folds"]]
    assert ends == sorted(ends)
    p = rc.predict(out["model"], df)
    assert p["available"] and abs(sum(p["classes"].values()) - 1) < 0.02


def test_train_refuses_tiny_data():
    assert rc.train(make_df(120))["trained"] is False


def test_rule_regime_bull_bear():
    assert "bullish" in rc.rule_based_regime(add_all(make_df(400, drift=0.01, vol=0.003)))["regime"]
    assert "bearish" in rc.rule_based_regime(add_all(make_df(400, drift=-0.01, vol=0.003)))["regime"]
    assert rc.rule_based_regime(add_all(make_df(60)))["regime"] == "unknown"


def test_volume_anomaly_detected():
    d = make_df(300)
    d.loc[d.index[-1], "volume"] = d["volume"].mean() * 40
    r = detect(d)
    assert r["latest_is_statistical_anomaly"] is True
