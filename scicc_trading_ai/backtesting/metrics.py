import numpy as np
import pandas as pd


def compute_metrics(equity: pd.Series, trades: list, bars_per_year=8760) -> dict:
    ret = equity.pct_change().dropna()
    total = float(equity.iloc[-1] / equity.iloc[0] - 1)
    dd = float((equity / equity.cummax() - 1).min())
    sharpe = float(ret.mean() / ret.std() * np.sqrt(bars_per_year)) if ret.std() > 0 else None
    neg = ret[ret < 0]
    sortino = float(ret.mean() / neg.std() * np.sqrt(bars_per_year)) if len(neg) > 1 and neg.std() > 0 else None
    pnl = [t["pnl_pct"] for t in trades]
    wins = [p for p in pnl if p > 0]
    losses = [p for p in pnl if p <= 0]
    gp, gl = sum(wins), -sum(losses)
    return {"total_return_pct": total * 100, "max_drawdown_pct": dd * 100, "sharpe": sharpe, "sortino": sortino, "trades": len(trades), "win_rate_pct": (len(wins) / len(pnl) * 100) if pnl else None, "profit_factor": (gp / gl) if gl > 0 else None, "avg_win_pct": float(np.mean(wins)) if wins else None, "avg_loss_pct": float(np.mean(losses)) if losses else None, "expectancy_pct": float(np.mean(pnl)) if pnl else None}
