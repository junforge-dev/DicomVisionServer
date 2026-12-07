"""Windows process ownership backed by radforge_ai.windows_slot."""
from radforge_ai.windows_slot import WindowsJob, WindowsSlot as _BaseWindowsSlot, _Kernel


class WindowsSlot(_BaseWindowsSlot):
    def __init__(self):
        super().__init__(mutex_name='Global\\DicomVisionLocalAi')
