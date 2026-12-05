"""Read bounded text files without following links below an import root."""

import os
import stat
from contextlib import ExitStack
from pathlib import Path

MAX_IMPORT_BYTES = 4 * 1024 * 1024


def is_binary(data: bytes) -> bool:
    sample = data[:8192]
    controls = sum(c == 127 or c < 32 and c not in (7, 8, 9, 10, 12, 13, 27) for c in sample)
    return b"\x00" in data or controls > len(sample) * 0.30


def read_document(root: Path, path: Path) -> str:
    relative = path.relative_to(root) if path.is_absolute() else path
    if ".." in relative.parts or not relative.parts:
        raise ValueError("invalid project-relative path")
    # Anchor every component to an already-open directory. A resolve/check
    # followed by read_text would let a renamed symlink escape the root.
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        directory = os.open(root, flags | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        for component in relative.parts[:-1]:
            directory = os.open(component, flags | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, directory)
        fd = os.open(relative.name, flags, dir_fd=directory)
        stack.callback(os.close, fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a file")
        with open(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        raise ValueError("file exceeds 4 MiB import limit")
    if is_binary(data):
        raise ValueError("binary file skipped")
    return data.decode("utf-8")
