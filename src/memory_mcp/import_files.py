"""Read bounded text files without following links below an import root."""

from __future__ import annotations

import os
import stat
from contextlib import ExitStack
from pathlib import Path

MAX_IMPORT_BYTES = 4 * 1024 * 1024


def _safe_resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _safe_stat(path: Path) -> os.stat_result | None:
    try:
        return os.stat(path)
    except OSError:
        return None


def _casefold_parts(path: Path) -> tuple[str, ...]:
    return tuple(part.casefold() for part in path.parts)


def sensitive_roots() -> tuple[Path, ...]:
    """System and credential directories that must never be imported."""
    home = Path.home()
    home_resolved = _safe_resolve(home)
    candidates = (
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / ".docker",
        home / ".config" / "gcloud",
        home_resolved / ".ssh",
        home_resolved / ".aws",
        home_resolved / ".gnupg",
        home_resolved / ".kube",
        home_resolved / ".docker",
        home_resolved / ".config" / "gcloud",
        Path("/etc"),
        Path("/private/etc"),
        Path("/proc"),
        Path("/sys"),
    )
    seen: set[Path] = set()
    roots: list[Path] = []
    for candidate in candidates:
        for variant in (candidate, _safe_resolve(candidate)):
            if variant not in seen:
                seen.add(variant)
                roots.append(variant)
    return tuple(roots)


def _sensitive_identity_sets() -> tuple[set[tuple[int, int]], set[tuple[str, ...]]]:
    """Return `(st_dev, st_ino)` identities and case-folded path tuples for denied dirs."""
    dir_ids: set[tuple[int, int]] = set()
    folded_paths: set[tuple[str, ...]] = set()
    for root in sensitive_roots():
        folded_paths.add(_casefold_parts(root))
        st = _safe_stat(root)
        if st is not None:
            dir_ids.add((st.st_dev, st.st_ino))
    return dir_ids, folded_paths


def is_sensitive_path(path: Path) -> bool:
    """Return True if path or any of its directory ancestors is a sensitive directory.

    Compares both filesystem identity `(st_dev, st_ino)` (catching case aliases
    on case-insensitive volumes and symlinked parents) and case-folded path
    parts (fallback when directories do not exist yet).
    """
    sensitive_ids, folded_roots = _sensitive_identity_sets()
    expanded = path.expanduser()
    variants = {expanded.absolute(), _safe_resolve(expanded)}
    for candidate in variants:
        for ancestor in (candidate, *candidate.parents):
            if _casefold_parts(ancestor) in folded_roots:
                return True
            if sensitive_ids:
                st = _safe_stat(ancestor)
                if st is not None and (st.st_dev, st.st_ino) in sensitive_ids:
                    return True
    return False


def is_binary(data: bytes) -> bool:
    sample = data[:8192]
    controls = sum(c == 127 or c < 32 and c not in (7, 8, 9, 10, 12, 13, 27) for c in sample)
    return b"\x00" in data or controls > len(sample) * 0.30


def read_document(root: Path, path: Path) -> str:
    relative = path.relative_to(root) if path.is_absolute() else path
    if ".." in relative.parts or not relative.parts:
        raise ValueError("invalid project-relative path")

    sensitive_ids, folded_roots = _sensitive_identity_sets()
    if is_sensitive_path(root):
        raise ValueError("sensitive directory not allowed")

    root_resolved = _safe_resolve(root)
    # Anchor every component to an already-open directory. A resolve/check
    # followed by read_text would let a renamed symlink escape the root.
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        directory = os.open(root, flags | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        root_st = os.fstat(directory)
        if (root_st.st_dev, root_st.st_ino) in sensitive_ids:
            raise ValueError("sensitive directory not allowed")

        current = root_resolved
        for component in relative.parts[:-1]:
            directory = os.open(component, flags | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, directory)
            current = current / component
            dir_st = os.fstat(directory)
            if (dir_st.st_dev, dir_st.st_ino) in sensitive_ids or (
                _casefold_parts(current) in folded_roots
            ):
                raise ValueError("sensitive directory not allowed")

        fd = os.open(relative.name, flags, dir_fd=directory)
        stack.callback(os.close, fd)
        file_st = os.fstat(fd)
        if (file_st.st_dev, file_st.st_ino) in sensitive_ids:
            raise ValueError("sensitive directory not allowed")
        if not stat.S_ISREG(file_st.st_mode):
            raise ValueError("not a file")
        with open(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        raise ValueError("file exceeds 4 MiB import limit")
    if is_binary(data):
        raise ValueError("binary file skipped")
    return data.decode("utf-8")
