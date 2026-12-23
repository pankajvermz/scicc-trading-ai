import numpy as np
import pandas as pd


def rank_assets(analyses: dict) -> list:
    """analyses: {symbol: analysis dict from analyze_frame}. Transparent ranking: explainable score + ADX + relative volume + 20-bar momentum."""
    rows = []
    for sym, a in analyses.items():
        o, s = a["observed"], a["interpretation"]["score"]
        if s is None:
            continue
        d = a["_frame"]
        mom = float(d["close"].iloc[-1] / d["close"].iloc[-21] - 1) * 100 if len(d) > 21 else None
        rows.append({"symbol": sym, "score": s, "label": a["interpretation"]["label"], "adx": o.get("adx"), "rel_volume": o.get("rel_volume"), "momentum_20_pct": None if mom is None else round(mom, 2), "rsi": o.get("rsi")})
    return sorted(rows, key=lambda r: (r["score"], r["momentum_20_pct"] or 0), reverse=True)
