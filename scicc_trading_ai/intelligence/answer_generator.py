"""Turns routed questions into evidence-backed answers. Every number comes from DataService output."""
import time
import requests
from .. import config
from ..backtesting.engine import backtest_named
from ..ml import anomaly_detection, asset_ranking
from ..ml.regime_classifier import rule_based_regime
from ..risk.risk_metrics import risk_snapshot
from .conversation_memory import ConversationMemory
from .market_reasoning import DataService
from .question_router import route

HELP = ("I answer from real market data only. Try: 'Analyse BTCUSDT', 'What about 4h?', 'Compare with ETH', 'Show the risk', "
        "'Is RSI overbought?', 'Identify support and resistance', 'Find the strongest altcoins', 'Find unusual market activity', "
        "'Backtest EMA cross on BTC', 'Which strategy performed better?', 'Analyse RELIANCE' (NSE stocks, delayed data).")


def _n(x, d=2):
    return "n/a" if x is None else f"{x:,.{d}f}"


def _quality_line(a):
    q = a["quality"]
    src = a.get("meta", {})
    s = f"Data: {src.get('exchange', 'stored')} {src.get('market', '')} via {src.get('source', 'local database')}, status={q['status']}"
    if q.get("issues"):
        s += " (" + "; ".join(q["issues"]) + ")"
    if a.get("live_error"):
        s += f" | live fetch failed, using stored candles: {a['live_error'][:160]}"
    return s


class Assistant:
    def __init__(self, service: DataService = None, memory: ConversationMemory = None, watchlist=None, llm=None):
        self.svc = service or DataService()
        self.mem = memory or ConversationMemory()
        self.watch = watchlist or config.CRYPTO_WATCHLIST
        self.llm = llm

    # ------------------------------------------------------------------
    def ask(self, text: str, session="default") -> dict:
        r = route(text)
        m = self.mem.get(session)
        syms = r["symbols"] or m["symbols"][:1]
        tf = r["timeframe"] or m["timeframe"] or config.DEFAULT_TIMEFRAME
        intent = r["intent"]
        if intent == "unknown" and m["symbols"]:
            intent = m["last_intent"] or "analyse"
        if intent == "compare" and len(r["symbols"]) == 1 and m["symbols"]:
            syms = [r["symbols"][0]] + [s for s in m["symbols"] if s != r["symbols"][0]][:1]
            syms = syms[::-1] if m["symbols"][0] != syms[0] else syms
        strategy = r["strategy"] or m["strategy"]
        if r["is_stock_question"] and not r["symbols"] and intent.startswith("scan"):
            watch = config.STOCK_WATCHLIST
        else:
            watch = self.watch
        try:
            fn = getattr(self, "_" + intent, None)
            if fn is None:
                ans = {"answer": "I could not tell what you want. " + HELP, "evidence": {}}
            else:
                ans = fn(syms, tf, strategy=strategy, watch=watch, text=text)
        except Exception as e:  # never crash the chat
            ans = {"answer": f"Something failed while answering ({type(e).__name__}: {e}). No data was invented.", "evidence": {}}
        used = ans.get("symbols", syms)
        self.mem.update(session, symbols=used, timeframe=tf if (r["timeframe"] or ans.get("symbols")) else None, strategy=strategy if r["strategy"] else None, intent=intent, summary=ans["answer"][:200])
        ans["intent"] = intent
        ans["context"] = {"symbols": used, "timeframe": tf}
        if self.llm:
            ans["answer_polished"] = self.llm(text, ans)
        return ans

    # ---- helpers -----------------------------------------------------
    def _need_symbol(self, syms):
        if not syms:
            return {"answer": "Which symbol? e.g. 'Analyse BTCUSDT' or 'Analyse RELIANCE'.", "evidence": {}}

    def _an(self, sym, tf):
        a = self.svc.analysis(sym, tf)
        return a

    def _fail(self, a):
        return {"answer": f"I cannot analyse {a['symbol']} {a['timeframe']}: {a['error']}. I will not guess prices.", "evidence": {"quality": a.get("quality")}}

    def _stale_warn(self, a):
        return "WARNING: data is stale - treat conclusions as historical, not live. " if a["quality"].get("stale") else ""

    # ---- intents -----------------------------------------------------
    def _help(self, syms, tf, **k):
        return {"answer": HELP, "evidence": {}}

    def _analyse(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        sym = syms[0]
        a = self._an(sym, tf)
        if not a["ok"]:
            return self._fail(a)
        o, i, st, lv = a["observed"], a["interpretation"], a["structure"], a["levels"]
        sup = ", ".join(_n(x["level"]) for x in lv["support"]) or "none detected"
        res = ", ".join(_n(x["level"]) for x in lv["resistance"]) or "none detected"
        reg = rule_based_regime(a["_frame"])
        txt = (f"{self._stale_warn(a)}{sym} {tf}: close {_n(o['close'], 4)}. OBSERVED: RSI {_n(o['rsi'], 1)}, MACD hist {_n(o['macd_hist'], 4)}, ADX {_n(o['adx'], 1)}, "
               f"EMA20/50/200 {_n(o['ema_20'], 2)}/{_n(o['ema_50'], 2)}/{_n(o['ema_200'], 2)}, ATR% {_n(o['atr_pct'])}, rel. volume {_n(o['rel_volume'])}. "
               f"STRUCTURE: {st['label']}" + (f", {st['bos']['type']} BOS at {_n(st['bos']['level'])}" if st.get('bos') else "") + f". LEVELS: support {sup}; resistance {res}. "
               f"REGIME (rules): {reg['regime']} ({reg.get('reason')}). VOLATILITY: {a['volatility'].get('regime')}. "
               f"INTERPRETATION: score {i['score']} ({i['label']}) - a rule-based vote, not a prediction. " + _quality_line(a))
        return {"answer": txt, "symbols": [sym], "evidence": {"observed": o, "structure": st, "levels": lv, "score_components": i["components"], "regime": reg, "quality": a["quality"]}}

    def _overview(self, syms, tf, watch=None, **k):
        rows = []
        for s in watch[:8]:
            a = self._an(s, tf)
            if a["ok"]:
                rows.append((s, a["interpretation"]["score"], a["interpretation"]["label"]))
        if not rows:
            return {"answer": "No watchlist data available right now (all sources failed). I will not guess.", "evidence": {}}
        bull = sum(1 for _, _, l in rows if l and "bullish" in l)
        bear = sum(1 for _, _, l in rows if l and "bearish" in l)
        txt = f"{tf} overview of {len(rows)} assets: {bull} bullish, {bear} bearish, {len(rows) - bull - bear} neutral. " + "; ".join(f"{s} {sc} ({l})" for s, sc, l in rows)
        return {"answer": txt, "evidence": {"rows": rows}}

    def _compare(self, syms, tf, **k):
        if len(syms) < 2:
            return {"answer": "Tell me two symbols to compare, e.g. 'Compare BTC and ETH'.", "evidence": {}, "symbols": syms}
        A = [self._an(s, tf) for s in syms[:2]]
        for a in A:
            if not a["ok"]:
                return self._fail(a)
        lines, ev = [], {}
        for a in A:
            o = a["observed"]
            lines.append(f"{a['symbol']}: score {a['interpretation']['score']} ({a['interpretation']['label']}), RSI {_n(o['rsi'], 1)}, ADX {_n(o['adx'], 1)}, ATR% {_n(o['atr_pct'])}, rel.vol {_n(o['rel_volume'])}")
            ev[a["symbol"]] = o
        ca = A[0]["_frame"]["close"].pct_change().tail(100).reset_index(drop=True)
        cb = A[1]["_frame"]["close"].pct_change().tail(100).reset_index(drop=True)
        corr = ca.corr(cb)
        stronger = max(A, key=lambda a: a["interpretation"]["score"])["symbol"]
        txt = f"{tf} comparison. " + " | ".join(lines) + f". Return correlation (last 100 bars): {_n(corr)}. Higher rule-based score: {stronger}. " + _quality_line(A[0])
        return {"answer": txt, "symbols": [a["symbol"] for a in A], "evidence": ev}

    def _rsi(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        r = a["observed"]["rsi"]
        state = "overbought (>=70)" if r >= 70 else "oversold (<=30)" if r <= 30 else "neutral"
        return {"answer": f"{self._stale_warn(a)}{syms[0]} {tf} RSI(14) = {_n(r, 1)} -> {state}. Overbought is not a sell signal by itself in strong trends (ADX {_n(a['observed']['adx'], 1)}). " + _quality_line(a), "symbols": [syms[0]], "evidence": {"rsi": r}}

    def _macd(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        o = a["observed"]
        d = a["_frame"]
        prev = d["macd_hist"].iloc[-2]
        cross = "bullish cross on the latest bar" if prev <= 0 < o["macd_hist"] else "bearish cross on the latest bar" if prev >= 0 > o["macd_hist"] else "no fresh cross"
        return {"answer": f"{self._stale_warn(a)}{syms[0]} {tf} MACD {_n(o['macd'], 4)}, signal {_n(o['macd_signal'], 4)}, histogram {_n(o['macd_hist'], 4)} ({'rising' if o['macd_hist'] > prev else 'falling'}); {cross}. " + _quality_line(a), "symbols": [syms[0]], "evidence": o}

    def _levels(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        lv, lq = a["levels"], a["liquidity"]
        f = lambda L: ", ".join(f"{_n(x['level'])} ({x['touches']}x)" for x in L) or "none detected"
        gaps = ", ".join(f"{g['type']} {_n(g['low'])}-{_n(g['high'])}" for g in lq["fair_value_gaps"]) or "none open"
        return {"answer": f"{syms[0]} {tf} price {_n(lv['price'], 4)}. Support (swing clusters): {f(lv['support'])}. Resistance: {f(lv['resistance'])}. Equal highs {lq['equal_highs']}, equal lows {lq['equal_lows']}. Open fair value gaps: {gaps}. " + _quality_line(a), "symbols": [syms[0]], "evidence": {"levels": lv, "liquidity": lq}}

    def _breakout(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        st, o = a["structure"], a["observed"]
        bos = st.get("bos")
        if not bos:
            txt = "No break of the last swing high/low on the latest close."
        else:
            vol_ok, adx_ok = (o["rel_volume"] or 0) >= 1.5, (o["adx"] or 0) >= 20
            sweeps = [s for s in a["liquidity"]["sweeps"] if s["index"] >= len(a["_frame"]) - 5]
            conf = ["volume " + ("confirms" if vol_ok else "does not confirm") + f" (rel.vol {_n(o['rel_volume'])})", "ADX " + ("supports" if adx_ok else "is weak") + f" ({_n(o['adx'], 1)})"]
            if sweeps:
                conf.append("a recent liquidity sweep raises false-breakout risk")
            txt = f"{bos['type'].capitalize()} break of {_n(bos['level'])} on close. Confirmation checklist: " + "; ".join(conf) + f". Verdict: {'confirmed by volume and trend strength' if vol_ok and adx_ok and not sweeps else 'NOT fully confirmed'}."
        return {"answer": f"{syms[0]} {tf}: {txt} " + _quality_line(a), "symbols": [syms[0]], "evidence": {"bos": bos, "rel_volume": o["rel_volume"], "adx": o["adx"]}}

    def _regime(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        reg = rule_based_regime(a["_frame"])
        return {"answer": f"{syms[0]} {tf} regime: {reg['regime']} ({reg.get('reason')}); volatility: {a['volatility'].get('regime')} (ATR% percentile {a['volatility'].get('percentile')}). " + _quality_line(a), "symbols": [syms[0]], "evidence": {"regime": reg, "volatility": a["volatility"]}}

    def _timeframes(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        m = self.svc.mtf(syms[0])
        parts = [f"{t}: {v['label']} ({v['score']})" if v.get("available") else f"{t}: n/a ({v['reason']})" for t, v in m.items() if t != "_alignment"]
        return {"answer": f"{syms[0]} multi-timeframe: " + "; ".join(parts) + f". Alignment: {m['_alignment']}.", "symbols": [syms[0]], "evidence": m}

    def _risk(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        rs = risk_snapshot(a)
        if not rs["available"]:
            return {"answer": rs["reason"], "evidence": rs}
        L, S = rs["long"], rs["short"]
        txt = (f"{syms[0]} {tf} risk: ATR% {_n(rs['atr_pct'])}, volatility regime {a['volatility'].get('regime')}, forecast {_n(a['volatility']['forecast'].get('horizon_pct'))}% over 10 bars (EWMA). "
               f"Illustration with $10,000 and 1% risk: long entry {_n(L['entry'], 4)}, 2xATR stop {_n(L['stop_2atr'], 4)}, size {_n(L['units'], 4)} units (${_n(L['notional'])}), 2R target {_n(L['target_2R'], 4)}; short stop {_n(S['stop_2atr'], 4)}. Not advice; execution is disabled.")
        return {"answer": txt, "symbols": [syms[0]], "evidence": rs}

    def _scan_strength(self, syms, tf, watch=None, **k):
        an = {}
        for s in watch:
            a = self._an(s, tf)
            if a["ok"]:
                an[s] = a
        rk = asset_ranking.rank_assets(an)
        if not rk:
            return {"answer": "No data available for the watchlist right now.", "evidence": {}}
        top = rk[:5]
        return {"answer": f"{tf} ranking by transparent score (+ADX, momentum): " + "; ".join(f"{r['symbol']} {r['score']} ({r['label']}, 20-bar {r['momentum_20_pct']}%)" for r in top) + f". Scanned {len(an)}/{len(watch)} symbols.", "evidence": {"ranking": rk}}

    def _scan_volume(self, syms, tf, watch=None, **k):
        rows = []
        for s in watch:
            a = self._an(s, tf)
            if a["ok"] and a["observed"]["rel_volume"]:
                d = a["_frame"]
                inc = bool(d["volume"].tail(3).is_monotonic_increasing)
                rows.append({"symbol": s, "rel_volume": a["observed"]["rel_volume"], "increasing_3_bars": inc})
        rows.sort(key=lambda r: -r["rel_volume"])
        hit = [r for r in rows if r["rel_volume"] >= 1.3 or r["increasing_3_bars"]]
        txt = ("Rising/high volume: " + "; ".join(f"{r['symbol']} {r['rel_volume']:.2f}x" for r in hit[:6])) if hit else "No watchlist symbol shows elevated volume right now."
        return {"answer": txt, "evidence": {"rows": rows}}

    def _anomaly(self, syms, tf, watch=None, **k):
        targets = syms or watch
        found = []
        for s in targets:
            r = self.svc.candles(s, tf, 500)
            if r["df"] is not None and len(r["df"]) > 60:
                an = anomaly_detection.detect(r["df"])
                if an["latest_is_statistical_anomaly"] or an["latest_isolation_forest_anomaly"]:
                    found.append(s)
        return {"answer": ("Unusual activity on the latest bar: " + ", ".join(found)) if found else f"No statistical anomalies on the latest {tf} bar across {len(targets)} symbols.", "symbols": syms or [], "evidence": {"flagged": found}}

    def _backtest(self, syms, tf, strategy=None, **k):
        if not syms:
            return self._need_symbol(syms)
        strategy = strategy or "ema_cross"
        r = self.svc.candles(syms[0], tf, 1000)
        if r["df"] is None or len(r["df"]) < 250:
            return {"answer": f"Need >= 250 candles to backtest; have {0 if r['df'] is None else len(r['df'])}.", "evidence": {}}
        bt = backtest_named(r["df"], strategy)
        o, i = bt["out_of_sample"]["metrics"], bt["in_sample"]["metrics"]
        f = lambda m: f"return {_n(m['total_return_pct'])}%, maxDD {_n(m['max_drawdown_pct'])}%, trades {m['trades']}, win {_n(m['win_rate_pct'], 0)}%, PF {_n(m['profit_factor'])}, Sharpe {_n(m['sharpe'])}"
        return {"answer": f"{strategy} on {syms[0]} {tf} ({len(r['df'])} candles, fees+slippage included, next-bar execution). In-sample: {f(i)}. OUT-OF-SAMPLE: {f(o)}. Past performance does not guarantee future results.", "symbols": [syms[0]], "evidence": bt}

    def _backtest_compare(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        r = self.svc.candles(syms[0], tf, 1000)
        if r["df"] is None or len(r["df"]) < 250:
            return {"answer": "Not enough candles for a fair strategy comparison.", "evidence": {}}
        res = {}
        for name in ("ema_cross", "rsi_reversion", "macd_cross", "supertrend"):
            res[name] = backtest_named(r["df"], name)["out_of_sample"]["metrics"]
        best = max(res, key=lambda n: res[n]["total_return_pct"])
        txt = "Out-of-sample comparison: " + "; ".join(f"{n}: {_n(m['total_return_pct'])}% (DD {_n(m['max_drawdown_pct'])}%, {m['trades']} trades)" for n, m in res.items()) + f". Best here: {best}. Single-period results; may not persist."
        return {"answer": txt, "symbols": [syms[0]], "evidence": res}

    def _history_compare(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        r = self.svc.candles(syms[0], tf, 1000)
        d = r["df"]
        if d is None or len(d) < 300:
            return {"answer": "Not enough stored history for analog search.", "evidence": {}}
        from ..ml.features import FEATURES, build_features
        import numpy as np
        f = build_features(d)
        X = f[FEATURES].dropna()
        if len(X) < 120:
            return {"answer": "Not enough feature history.", "evidence": {}}
        Z = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
        cur = Z.iloc[-1]
        dist = ((Z.iloc[:-15] - cur) ** 2).sum(axis=1) ** 0.5
        idx = dist.nsmallest(5).index.tolist()
        outs = []
        for i in idx:
            pos = d.index.get_loc(i)
            if pos + 12 < len(d):
                outs.append(float(d["close"].iloc[pos + 12] / d["close"].iloc[pos] - 1) * 100)
        txt = f"Found {len(idx)} historical bars most similar to now by indicator state. 12 bars later, price changed: " + ", ".join(f"{x:+.2f}%" for x in outs) + (f" (mean {sum(outs) / len(outs):+.2f}%)" if outs else "") + ". Small sample; descriptive only."
        return {"answer": txt, "symbols": [syms[0]], "evidence": {"analog_returns_pct": outs}}

    def _explain_signal(self, syms, tf, **k):
        if not syms:
            return self._need_symbol(syms)
        a = self._an(syms[0], tf)
        if not a["ok"]:
            return self._fail(a)
        comp = a["interpretation"]["components"]
        lines = [f"{c['note']} -> {'bullish' if c['vote'] > 0 else 'bearish' if c['vote'] < 0 else 'neutral'} (weight {c['weight']})" for c in comp]
        return {"answer": f"Why {syms[0]} {tf} scores {a['interpretation']['score']} ({a['interpretation']['label']}): " + "; ".join(lines), "symbols": [syms[0]], "evidence": {"components": comp}}


def ollama_polisher(question, ans):
    """Optional: rephrase the already-computed answer with a local Ollama model. Numbers come from `ans`; the LLM only rewords."""
    if not config.OLLAMA_URL:
        return None
    try:
        prompt = ("Rewrite the following trading data summary in clear plain language. Do not add, change or invent any number or fact.\n\nQuestion: " + question + "\n\nSummary:\n" + ans["answer"])
        r = requests.post(config.OLLAMA_URL.rstrip("/") + "/api/generate", json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=60)
        return r.json().get("response")
    except Exception:
        return None
