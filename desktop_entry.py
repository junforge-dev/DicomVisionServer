import multiprocessing
import json
import sys

def main() -> None:
    if sys.argv[1:2] in (['--install-radiomics'], ['--install-totalseg'], ['--install-nodules']):
        from app.services.local_ai.managed_tools import cli
        cli(sys.argv[2:], sys.argv[1].removeprefix('--install-'))
        return
    if "--self-test" in sys.argv:
        from app.services.desktop_self_test import run_self_test

        print(json.dumps(run_self_test()))
        return
    from app.core.config import get_settings
    from app.main import app
    import uvicorn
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
