# SCICC Trading AI

Research-only trading intelligence: public exchange data (Binance/Bybit/OKX), NSE stocks (Yahoo Finance, delayed/unofficial), technical indicators, market structure, regime ML, backtesting, risk, and a local question-answering assistant. No commercial AI API required (optional local Ollama polishing via `OLLAMA_URL`). Trade execution is disabled. Nothing here is financial advice.

## Run
    pip install -r requirements.txt
    python -m pytest -q
    python main.py serve          # API + web app at http://localhost:8000/app/
    python main.py ask "Analyse BTCUSDT"
Docker: `docker build -t scicc . && docker run -p 8000:8000 -v scicc-data:/data -e SCICC_API_KEY=secret scicc`

## Deploy on a VPS
Install Docker, clone repo, run the Docker command above, put Caddy/nginx with HTTPS in front (port 443 -> 8000). Set `SCICC_API_KEY`.

## Android APK
Tag a release (`git tag v1.0 && git push --tags`) or run the "Build APK" workflow (Actions tab). Tagged builds attach the APK under Releases: share that link. On first launch open Settings in the app and enter your server URL and API key. The APK is debug-signed (sideload only). The workflow has not been run yet, so the first build may need fixes.

## n8n
Import `n8n/*.json`. Set env vars `SCICC_URL`, `SCICC_API_KEY`. TradingView alert -> `https://<n8n>/webhook/scicc-tradingview`; Pine template in `pine/`. Only the chat and TradingView workflows are included so far; ingestion, scanner, backtest, monitoring workflows are not yet built.

## Limits
Stock data is delayed and unofficial. Stale/incomplete data is flagged, never filled in. Backtests are not predictions. Only the regime classifier (Model A) and anomaly detection are implemented among the planned ML models.
