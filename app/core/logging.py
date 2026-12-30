import logging
import sys

from app.core.config import get_settings


_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class _DimseDiagnostics(logging.Handler):
    """Report library failures without formatting identifiers, peer text or tracebacks."""

    def emit(self, record: logging.LogRecord) -> None:
        error = record.exc_info[0] if record.exc_info else None
        logging.getLogger("app.pacs").log(
            record.levelno, "DIMSE stage=%s category=%s", record.name,
            error.__name__ if error else record.levelname,
        )


def setup_logging() -> None:
    settings = get_settings()
    # HTTPX includes the full URL at INFO. QIDO filters can identify a patient.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # C-FIND logs complete patient identifiers at INFO. Warnings and errors
    # can include the same values, even when request logging is disabled.
    dimse = logging.getLogger("pynetdicom")
    dimse.setLevel(logging.WARNING)
    dimse.propagate = False
    if not any(isinstance(handler, _DimseDiagnostics) for handler in dimse.handlers):
        dimse.addHandler(_DimseDiagnostics(logging.WARNING))
    if settings.app_env.lower() in {"prod", "production"}:
        # Uvicorn logs the complete request target, including query parameters.
        # The web gateway retains method, status, byte count and timing.
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(settings.log_level.upper())
        return

    logging.basicConfig(
        level=settings.log_level.upper(),
        format=_LOG_FORMAT,
        stream=sys.stdout,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
