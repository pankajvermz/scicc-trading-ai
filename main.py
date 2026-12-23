"""CLI + server entry point.
  python main.py serve            # API + web app on :8000
  python main.py ask "Analyse BTCUSDT"
  python main.py ingest BTCUSDT 1h
  python main.py train BTCUSDT 1h
"""
import sys
import json
from scicc_trading_ai.data import historical_data as hd
from scicc_trading_ai.intelligence.answer_generator import Assistant
from scicc_trading_ai.intelligence.market_reasoning import DataService


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "serve"
    if cmd == "serve":
        import uvicorn
        from scicc_trading_ai.api.endpoints import make_app
        uvicorn.run(make_app(), host="0.0.0.0", port=8000)
    elif cmd == "ask":
        print(Assistant().ask(" ".join(argv[2:]))["answer"])
    elif cmd == "ingest":
        con = hd.connect()
        print(json.dumps(hd.update_symbol(con, argv[2].upper(), argv[3] if len(argv) > 3 else "1h", 1000), default=str, indent=2))
    elif cmd == "train":
        from scicc_trading_ai.ml import regime_classifier as rc
        svc = DataService()
        r = svc.candles(argv[2].upper(), argv[3] if len(argv) > 3 else "1h", 1000)
        if r["df"] is None:
            sys.exit(f"no data: {r['error']}")
        out = rc.train(r["df"], "regime_model.pkl")
        out.pop("model", None)
        print(json.dumps(out, indent=2, default=str))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
