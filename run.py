import uvicorn
from app.core.config import WEBSOCKET_PING_TIMEOUT, get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        ws_ping_timeout=WEBSOCKET_PING_TIMEOUT,
        reload=settings.app_env == "development",
    )
