import os
import stat
from typing import NamedTuple


class FileStamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, info: os.stat_result) -> "FileStamp":
        if not stat.S_ISREG(info.st_mode):
            raise OSError("Not a regular source file")
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
