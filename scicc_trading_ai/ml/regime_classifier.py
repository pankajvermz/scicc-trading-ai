"""Model A: market regime classifier + rule-based regime (always available, explainable)."""
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from .features import FEATURES, build_features, forward_labels
from .model_validation import walk_forward

HORIZON = 12


def rule_based_regime(df_ind: pd.DataFrame) -> dict:
    """df_ind: output of add_all. Deterministic regime from observed indicators."""
    r = df_ind.iloc[-1]
    if pd.isna(r.get("adx")) or pd.isna(r.get("ema_50")) or pd.isna(r.get("ema_200")):
        return {"regime": "unknown", "reason": "not enough history for ADX/EMA50/EMA200"}
    up = r["close"] > r["ema_50"] and r["ema_20"] > r["ema_50"]
    dn = r["close"] < r["ema_50"] and r["ema_20"] < r["ema_50"]
    trending = r["adx"] >= 25
    strong = r["adx"] >= 40
    if up and trending:
        reg = "strong bullish" if strong else "bullish"
    elif dn and trending:
        reg = "strong bearish" if strong else "bearish"
    else:
        reg = "sideways"
    return {"regime": reg, "adx": round(float(r["adx"]), 2), "reason": f"close {'>' if r['close'] > r['ema_50'] else '<'} EMA50, EMA20 {'>' if r['ema_20'] > r['ema_50'] else '<'} EMA50, ADX {r['adx']:.1f}"}


def _factory():
    return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=7, n_jobs=-1, class_weight="balanced_subsample")


def train(df: pd.DataFrame, path=None) -> dict:
    """Train + walk-forward validate. Refuses to ship a model that does not beat the majority-class baseline."""
    f = build_features(df)
    y = forward_labels(f["close"], HORIZON)
    ok = f[FEATURES].notna().all(axis=1) & y.notna()
    X, y = f.loc[ok, FEATURES], y[ok]
    if len(X) < 300 or y.nunique() < 2:
        return {"trained": False, "reason": f"need >= 300 labelled rows and >= 2 classes (have {len(X)} rows, {y.nunique()} classes)"}
    report = walk_forward(_factory, X, y, n_splits=5, gap=HORIZON)
    model = _factory().fit(X, y)
    meta = {"name": "regime_classifier", "version": time.strftime("%Y%m%d%H%M%S"), "rows": len(X), "classes": sorted(y.unique().tolist()), "validation": {k: v for k, v in report.items() if k != "folds"}, "folds": report["folds"]}
    result = {"trained": True, "deployable": bool(report["beats_baseline"]), "meta": meta}
    if path:
        with open(path, "wb") as fh:
            pickle.dump({"model": model, "meta": meta}, fh)
        with open(path + ".json", "w") as fh:
            json.dump(meta, fh, indent=2)
    result["model"] = model
    return result


def predict(model, df: pd.DataFrame) -> dict:
    f = build_features(df)
    row = f[FEATURES].iloc[[-1]]
    if row.isna().any(axis=None):
        return {"available": False, "reason": "insufficient history for features"}
    proba = model.predict_proba(row)[0]
    return {"available": True, "classes": dict(zip(model.classes_, [round(float(p), 3) for p in proba])), "note": "Model output; probabilities are uncalibrated unless validated on held-out data."}
