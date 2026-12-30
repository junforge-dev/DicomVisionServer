import multiprocessing
import json
import sys


def _configure_desktop_origins(settings) -> None:
    # The packaged Electron reader loads file://, which sends Origin: null.
    # Never apply that exception to the standalone service or override user policy.
    if (
        settings.app_host in {"127.0.0.1", "::1"}
        and settings.local_ai_allow_null_origin
        and "cors_origins" not in settings.model_fields_set
        and settings.cors_origins == ["same-origin"]
    ):
        settings.cors_origins = ["same-origin", "null"]


def main() -> None:
    if sys.argv[1:2] in (['--install-radiomics'], ['--install-totalseg'], ['--install-nodules']):
        from app.services.local_ai.managed_tools import cli
        cli(sys.argv[2:], sys.argv[1].removeprefix('--install-'))
        return
    if "--self-test" in sys.argv:
        from app.services.desktop_self_test import run_self_test

        print(json.dumps(run_self_test()))
        return
    from app.core.config import WEBSOCKET_PING_TIMEOUT, get_settings
    settings = get_settings()
    settings._frozen_reader = bool(getattr(sys, "frozen", False)) and settings.app_host in {"127.0.0.1", "::1"}
    _configure_desktop_origins(settings)
    from app.main import app
    import uvicorn
    uvicorn.run(
        app,
        host=settings.app_host,
        port=settings.app_port,
        ws_ping_timeout=WEBSOCKET_PING_TIMEOUT,
        reload=False,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
