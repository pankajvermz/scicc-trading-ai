import numpy as np
import pandas as pd
from conftest import make_df
from scicc_trading_ai.backtesting.engine import backtest_named, run_backtest, split_in_out_sample
from scicc_trading_ai.backtesting.strategy import STRATEGIES
from scicc_trading_ai.risk.position_sizing import position_size, risk_reward


def test_no_lookahead_perfect_foresight_signal_is_not_free(df):
    """A signal equal to the SAME bar's direction would look amazing if executed on that bar. With next-bar execution it must not."""
    cheat = pd.Series(np.sign(df["close"] - df["open"]), index=df.index)
    res = run_backtest(df, cheat, fee_pct=0, slippage_pct=0)
    assert res["metrics"]["total_return_pct"] < 200  # not the astronomical result same-bar execution would give


def test_fees_reduce_returns(df):
    sig = STRATEGIES["ema_cross"](df)
    a = run_backtest(df, sig, fee_pct=0, slippage_pct=0)["metrics"]["total_return_pct"]
    b = run_backtest(df, sig, fee_pct=0.2, slippage_pct=0.1)["metrics"]["total_return_pct"]
    assert b < a


def test_stop_loss_caps_loss():
    n = 50
    close = np.concatenate([np.full(10, 100.0), np.linspace(100, 60, 40)])
    d = pd.DataFrame({"ts": np.arange(n) * 3600, "open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": np.ones(n)})
    sig = pd.Series([1] * n)
    r = run_backtest(d, sig, fee_pct=0, slippage_pct=0, stop_loss_pct=5)
    assert r["trades"][0]["reason"] == "stop" and r["trades"][0]["pnl_pct"] > -7


def test_oos_split_chronological_and_metrics_present(df):
    a, b = split_in_out_sample(df)
    assert a["ts"].iloc[-1] < b["ts"].iloc[0]
    res = backtest_named(df, "macd_cross")
    m = res["out_of_sample"]["metrics"]
    for k in ["total_return_pct", "max_drawdown_pct", "win_rate_pct", "profit_factor", "sharpe", "sortino", "expectancy_pct", "trades", "avg_win_pct", "avg_loss_pct"]:
        assert k in m
    assert m["max_drawdown_pct"] <= 0


def test_all_strategies_run(df):
    for n in STRATEGIES:
        assert backtest_named(df, n)["out_of_sample"]["metrics"]["trades"] >= 0


def test_position_sizing():
    p = position_size(10000, 1, 100, 95)
    assert abs(p["units"] * 5 - 100) < 1e-9
    assert risk_reward(100, 95, 110) == 2
