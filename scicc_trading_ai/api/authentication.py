import hmac
from fastapi import Header, HTTPException
from .. import config


def require_key(x_api_key: str = Header(default="")):
    if config.API_KEY and not hmac.compare_digest(x_api_key, config.API_KEY):
        raise HTTPException(status_code=401, detail="invalid API key")
