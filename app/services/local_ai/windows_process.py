"""Windows process ownership backed by isotome_ai.windows_slot."""
from isotome_ai.windows_slot import WindowsJob, WindowsSlot as _BaseWindowsSlot, _Kernel


class WindowsSlot(_BaseWindowsSlot):
    def __init__(self):
        super().__init__(mutex_name='Global\\DicomVisionLocalAi')
