"""DataService: gets candles (DB first, live fetch if needed), validates, and runs analysis. Never fabricates."""
import time
from ..data import historical_data as hd
from ..data.data_validator import validate_candles
from ..data.exchange_connectors import SourceError, fetch_candles
from ..indicators.analysis import analyze_frame, multi_timeframe


class DataService:
    def __init__(self, con=None, fetcher=None):
        self.con = con or hd.connect()
        self.fetcher = fetcher or fetch_candles  # injectable for tests

    def candles(self, symbol, tf, limit=500, refresh=True):
        """Returns dict(df, quality, meta, error). Falls back to stored history with a stale warning if live sources fail."""
        err = None
        meta = {}
        if refresh:
            try:
                df, meta = self.fetcher(symbol, tf, limit)
                hd.save_candles(self.con, symbol, tf, df, meta)
            except SourceError as e:
                err = str(e)
        df = hd.load_candles(self.con, symbol, tf, limit)
        if df.empty:
            return {"df": None, "quality": validate_candles(df, tf), "meta": meta, "error": err or "no data stored"}
        q = validate_candles(df, tf)
        return {"df": df, "quality": q, "meta": meta, "error": err}

    def analysis(self, symbol, tf, limit=500):
        r = self.candles(symbol, tf, limit)
        if r["df"] is None or len(r["df"]) < 30:
            return {"ok": False, "symbol": symbol, "timeframe": tf, "error": r["error"] or "not enough candles", "quality": r["quality"]}
        a = analyze_frame(r["df"])
        a.update({"ok": True, "symbol": symbol, "timeframe": tf, "quality": r["quality"], "meta": r["meta"], "live_error": r["error"]})
        return a

    def mtf(self, symbol, tfs=("15m", "1h", "4h", "1d")):
        frames = {}
        for tf in tfs:
            r = self.candles(symbol, tf, 300)
            frames[tf] = r["df"]
        return multi_timeframe(frames)
