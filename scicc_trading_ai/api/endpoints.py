import hmac
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
from .. import config
from ..data import historical_data as hd
from ..data.tradingview_webhook import store_alert
from ..intelligence.answer_generator import Assistant, ollama_polisher
from ..intelligence.market_reasoning import DataService
from .authentication import require_key


def make_app(assistant: Assistant | None = None, con=None) -> FastAPI:
    app = FastAPI(title="SCICC Trading Intelligence", version="1.0")
    app.add_middleware(__import__("fastapi.middleware.cors", fromlist=["CORSMiddleware"]).CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    con = con or hd.connect()
    asst = assistant or Assistant(DataService(con), llm=ollama_polisher if config.OLLAMA_URL else None)

    class Chat(BaseModel):
        message: str
        session: str = "default"

    @app.get("/health")
    def health():
        return {"status": "ok", "execution_enabled": config.TRADING_EXECUTION_ENABLED}

    @app.post("/chat", dependencies=[Depends(require_key)])
    def chat(b: Chat):
        return JSONResponse(_clean(asst.ask(b.message, b.session)))

    @app.get("/analyze/{symbol}", dependencies=[Depends(require_key)])
    def analyze(symbol: str, timeframe: str = "1h"):
        a = asst.svc.analysis(symbol.upper(), timeframe)
        a.pop("_frame", None)
        return JSONResponse(_clean(a))

    @app.post("/webhook/tradingview")
    async def tv(request: Request):
        body = await request.json()
        if config.TV_WEBHOOK_SECRET and not hmac.compare_digest(str(body.get("secret", "")), config.TV_WEBHOOK_SECRET):
            raise HTTPException(401, "bad secret")
        body.pop("secret", None)
        try:
            return store_alert(con, body)
        except ValueError as e:
            raise HTTPException(400, str(e))

    static = os.path.join(os.path.dirname(__file__), "..", "..", "web")
    if os.path.isdir(static):
        app.mount("/app", StaticFiles(directory=static, html=True), name="web")
    return app


def _clean(o):
    import numpy as np
    import pandas as pd
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if k != "_frame"}
    if isinstance(o, (list, tuple)):
        return [_clean(x) for x in o]
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o
