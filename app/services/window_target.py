"""Check a window edit against the target's displayed calibration."""
from contextlib import contextmanager

from fastapi import HTTPException

from app.services.series_references import registered_data_version
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry


class WindowSourceChanged(HTTPException):
    def __init__(self):
        super().__init__(409, {"code": "window-source-changed"})


def check_window_target(view, series, payload, *, version=None):
    if payload.expected_pet_unit is not None:
        if (view.view_type not in {"PET", "MPR", "AX", "COR", "SAG"} or not view.is_initialized
                or (series.modality or "").strip().upper() not in {"PT", "PET"}
                or (version is not None and version != payload.expected_data_version)):
            raise WindowSourceChanged()
        group = view.view_group if view.view_type != "PET" else None
        if (group.pet_unit if group is not None else view.pet_unit) != payload.expected_pet_unit:
            raise WindowSourceChanged()
        return
    # A remote and a numeric Stack share the same registered version. Same-domain
    # adjacent slices need no extra presentation and can follow the same gesture.
    if (view.view_type != "Stack" or not view.is_initialized
            or not 0 <= view.current_index < len(series.instances)
            or series.window_domain_id(series.instances[view.current_index]) != payload.expected_window_domain
            or (version is not None and version != payload.expected_data_version)):
        raise WindowSourceChanged()


@contextmanager
def commit_window(view, series, payload):
    # The normal path reuses the version already emitted with the displayed frame.
    # An unchanged re-registration may replace the record before the next render.
    version = series.volume_cache_key or registered_data_version(series)
    if not version:
        raise WindowSourceChanged()
    with series_registry.publication_guard(), view_registry.publication_guard():
        if (series_registry.get(view.series_id, workspace_id=view.workspace_id) is not series
                or view_registry.get(view.view_id, workspace_id=view.workspace_id) is not view):
            raise WindowSourceChanged()
        check_window_target(view, series, payload, version=version)
        yield
