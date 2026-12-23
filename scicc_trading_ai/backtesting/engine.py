import numpy as np
import pandas as pd
from .metrics import compute_metrics
from .strategy import STRATEGIES


def run_backtest(df: pd.DataFrame, signal: pd.Series, fee_pct=0.06, slippage_pct=0.02, stop_loss_pct=None, take_profit_pct=None, trailing_stop_pct=None, risk_per_trade_pct=None, leverage=1.0, allow_short=True, funding_pct_per_bar=0.0, bars_per_year=8760, initial=10000.0) -> dict:
    """Next-bar-open execution. Stops/targets checked on bar high/low; if both are touched in one bar the stop is assumed first (conservative)."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    sig = signal.shift(1).fillna(0).values  # signal known at t-1 close -> act at t open
    cost = (fee_pct + slippage_pct) / 100
    eq, equity = initial, [initial]
    pos, entry, peak, size_frac = 0, 0.0, 0.0, 1.0
    trades = []

    def close_trade(price, i, reason):
        nonlocal eq, pos
        gross = pos * (price / entry - 1) * leverage * size_frac
        net = gross - 2 * cost * leverage * size_frac
        eq *= 1 + net
        trades.append({"side": "long" if pos > 0 else "short", "entry": entry, "exit": price, "exit_index": i, "reason": reason, "pnl_pct": net * 100})
        pos = 0
    for i in range(len(df)):
        if pos != 0:
            sl = (entry * (1 - stop_loss_pct / 100) if pos > 0 else entry * (1 + stop_loss_pct / 100)) if stop_loss_pct else None
            tp = (entry * (1 + take_profit_pct / 100) if pos > 0 else entry * (1 - take_profit_pct / 100)) if take_profit_pct else None
            if trailing_stop_pct:
                peak = max(peak, h[i]) if pos > 0 else min(peak, l[i])
                ts_ = peak * (1 - trailing_stop_pct / 100) if pos > 0 else peak * (1 + trailing_stop_pct / 100)
                sl = max(sl, ts_) if (sl and pos > 0) else min(sl, ts_) if (sl and pos < 0) else ts_
            hit = None
            if sl is not None and ((pos > 0 and l[i] <= sl) or (pos < 0 and h[i] >= sl)):
                hit = (min(sl, o[i]) if pos > 0 else max(sl, o[i]), "stop")
            elif tp is not None and ((pos > 0 and h[i] >= tp) or (pos < 0 and l[i] <= tp)):
                hit = (tp, "take_profit")
            if hit:
                close_trade(hit[0], i, hit[1])
            else:
                eq *= 1 - abs(funding_pct_per_bar) / 100 * leverage * size_frac if funding_pct_per_bar else 1
        want = int(sig[i]) if (allow_short or sig[i] > 0) else 0
        if pos != 0 and want != pos:
            close_trade(o[i], i, "signal")
        if pos == 0 and want != 0 and not (i > 0 and trades and trades[-1]["exit_index"] == i and trades[-1]["reason"] != "signal"):
            pos, entry, peak = want, o[i], o[i]
            size_frac = 1.0
            if risk_per_trade_pct and stop_loss_pct:
                size_frac = min(1.0, risk_per_trade_pct / (stop_loss_pct * leverage))
        mtm = eq * (1 + (pos * (c[i] / entry - 1) * leverage * size_frac if pos else 0))
        equity.append(mtm)
    if pos != 0:
        close_trade(c[-1], len(df) - 1, "end_of_data")
        equity[-1] = eq
    ser = pd.Series(equity[1:], index=df.index)
    return {"metrics": compute_metrics(ser, trades, bars_per_year), "trades": trades[-20:], "equity_last": float(ser.iloc[-1]), "assumptions": {"fee_pct": fee_pct, "slippage_pct": slippage_pct, "leverage": leverage, "execution": "next bar open", "disclaimer": "Backtests are not guarantees of future performance."}}


def split_in_out_sample(df, frac=0.7):
    k = int(len(df) * frac)
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)


def backtest_named(df, name, oos=True, **kw):
    fn = STRATEGIES[name]
    if not oos:
        return {"full": run_backtest(df, fn(df), **kw)}
    ins, out = split_in_out_sample(df)
    return {"in_sample": run_backtest(ins, fn(ins), **kw), "out_of_sample": run_backtest(out, fn(out), **kw)}
