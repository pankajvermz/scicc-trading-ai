"""Walk-forward validation (expanding window, chronological; never random splits)."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit


def walk_forward(model_factory, X: pd.DataFrame, y: pd.Series, n_splits=5, gap=12):
    """gap = label horizon: drop the last `gap` training rows so their forward labels cannot overlap the test period."""
    tss = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    folds = []
    for tr, te in tss.split(X):
        m = model_factory()
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        base = y.iloc[tr].mode().iloc[0]
        folds.append({"train_end": int(tr[-1]), "test_size": len(te), "acc": accuracy_score(y.iloc[te], pred), "f1_macro": f1_score(y.iloc[te], pred, average="macro"), "baseline_acc": accuracy_score(y.iloc[te], [base] * len(te))})
    acc = float(np.mean([f["acc"] for f in folds]))
    base = float(np.mean([f["baseline_acc"] for f in folds]))
    return {"folds": folds, "mean_acc": acc, "mean_f1_macro": float(np.mean([f["f1_macro"] for f in folds])), "baseline_acc": base, "beats_baseline": acc > base, "edge_vs_baseline": acc - base}
