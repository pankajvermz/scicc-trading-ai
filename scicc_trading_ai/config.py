import os

DB_PATH = os.getenv("SCICC_DB", "scicc.db")
API_KEY = os.getenv("SCICC_API_KEY", "")  # required for API when set
TV_WEBHOOK_SECRET = os.getenv("SCICC_TV_SECRET", "")
TRADING_EXECUTION_ENABLED = False  # research only; never executes trades
OLLAMA_URL = os.getenv("OLLAMA_URL", "")  # optional local LLM phrasing, e.g. http://localhost:11434
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
DEFAULT_TIMEFRAME = "1h"
TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
CRYPTO_WATCHLIST = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT"]
STOCK_WATCHLIST = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "SBIN"]
