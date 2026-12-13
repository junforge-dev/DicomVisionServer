import os
import stat
from pathlib import Path
from typing import BinaryIO, NamedTuple

from isotome_core.source_identity import file_revision

_WINDOWS = os.name == "nt"


class FileStamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime_ns: int
    change: int | str

    @classmethod
    def from_stat(cls, info: os.stat_result) -> "FileStamp":
        if not stat.S_ISREG(info.st_mode):
            raise OSError("Not a regular source file")
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    @classmethod
    def _with_file_revision(cls, path: Path, info: os.stat_result) -> "FileStamp":
        stamp = cls.from_stat(info)
        if not _WINDOWS:
            return stamp
        # Python's Windows st_ctime may describe creation. Verify the path
        # still identifies the file we opened before taking its NT change time.
        revision = file_revision(path)
        if stamp[:4] != (revision.device, revision.inode, revision.size, revision.mtime_ns):
            raise OSError("DICOM source changed while reading its revision")
        return stamp._replace(change=revision.change)

    @classmethod
    def from_path(cls, path: Path) -> "FileStamp":
        return cls._with_file_revision(path, path.stat())

    @classmethod
    def from_stream(cls, path: Path, stream: BinaryIO) -> "FileStamp":
        return cls._with_file_revision(path, os.fstat(stream.fileno()))
