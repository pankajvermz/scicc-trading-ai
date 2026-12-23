import time


class ConversationMemory:
    """Per-session context so follow-ups like 'what about 4h?' or 'compare with ETH' work."""

    def __init__(self, max_sessions=1000):
        self.s = {}
        self.max = max_sessions

    def get(self, sid):
        return self.s.setdefault(sid, {"symbols": [], "timeframe": None, "strategy": None, "last_intent": None, "history": [], "t": time.time()})

    def update(self, sid, symbols=None, timeframe=None, strategy=None, intent=None, summary=None):
        m = self.get(sid)
        if symbols:
            m["symbols"] = symbols + [x for x in m["symbols"] if x not in symbols]
            m["symbols"] = m["symbols"][:5]
        if timeframe:
            m["timeframe"] = timeframe
        if strategy:
            m["strategy"] = strategy
        if intent:
            m["last_intent"] = intent
        if summary:
            m["history"] = (m["history"] + [summary])[-10:]
        m["t"] = time.time()
        if len(self.s) > self.max:
            for k in sorted(self.s, key=lambda k: self.s[k]["t"])[:100]:
                self.s.pop(k, None)
        return m
