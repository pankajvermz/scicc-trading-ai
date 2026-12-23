def position_size(equity, risk_pct, entry, stop):
    """Units such that hitting the stop loses risk_pct of equity."""
    dist = abs(entry - stop)
    if dist <= 0:
        raise ValueError("stop must differ from entry")
    units = equity * risk_pct / 100 / dist
    return {"units": units, "notional": units * entry, "risk_amount": equity * risk_pct / 100}


def atr_stop(entry, atr, side="long", mult=2.0):
    return entry - mult * atr if side == "long" else entry + mult * atr


def risk_reward(entry, stop, target):
    risk, reward = abs(entry - stop), abs(target - entry)
    return reward / risk if risk else None
