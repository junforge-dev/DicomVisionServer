from contextlib import contextmanager
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import pytest


@contextmanager
def synthetic_worker_slot(directory):
    """Run synthetic workers against a real OS lock private to this test."""
    from app.services.local_ai import process, windows_process
    from isotome_ai.windows_slot import WindowsSlot

    initialize = process._Slot.__init__
    path = str(directory.with_name(directory.name + '.worker.lock'))
    mutex = f'Local\\DicomVisionTest-{uuid5(NAMESPACE_URL, path)}'

    def initialize_slot(slot):
        initialize(slot)
        slot._posix_lock_path = path

    def initialize_windows_mutex(slot):
        WindowsSlot.__init__(slot, mutex_name=mutex)

    with (
        patch.object(process._Slot, '__init__', initialize_slot),
        patch.object(windows_process.WindowsSlot, '__init__', initialize_windows_mutex),
    ):
        yield


@pytest.fixture
def isolated_worker_slot(tmp_path):
    with synthetic_worker_slot(tmp_path):
        yield
