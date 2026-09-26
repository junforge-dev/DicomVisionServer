import multiprocessing
import json
import sys

from app.core.config import get_settings
from app.main import app
import uvicorn


def main() -> None:
    if "--self-test" in sys.argv:
        from app.services.desktop_self_test import run_self_test

        print(json.dumps(run_self_test()))
        return
    settings = get_settings()
    uvicorn.run(
        app,
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
