"""Publish one new Lightning checkpoint in a private Linux replay directory.

The caller supplies the existing serialized bytes and owns the directory as
its single writer. The hard link publishes the complete file without replacing
any name. An exception after that point leaves the published file intact.
Only the caller's temporary name is eligible for cleanup.
"""

import errno
import os
import re
import stat
import tempfile
from pathlib import Path
from time import perf_counter_ns

PHASES = (
    "open_ns",
    "write_ns",
    "sync_ns",
    "close_ns",
    "link_ns",
    "unlink_ns",
    "dir_sync_ns",
    "verify_ns",
)
FIELDS = {*PHASES, "version", "bytes", "write_calls", "dir_synced", "total_ns"}


def _require(ok):
    if not ok:
        raise ValueError("Invalid local checkpoint publication")


def validate(row):
    """Verify the numeric receipt without importing the training runtime."""
    _require(
        type(row) is dict
        and row.keys() == FIELDS
        and all(type(v) is int and 0 <= v < 2**63 for v in row.values())
        and row["version"] == 1
        and 1 <= row["write_calls"] <= row["bytes"]
        and row["dir_synced"] in (0, 1)
        and all(row[k] > 0 for k in PHASES)
        and row["total_ns"] == sum(row[k] for k in PHASES)
    )
    return row


def _absent(fd, name):
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise FileExistsError("Checkpoint name is already occupied")


def _directory(path, fd):
    current = os.fstat(fd)
    _require(
        stat.S_ISDIR(current.st_mode)
        and stat.S_IMODE(current.st_mode) == 0o700
        and current.st_uid == os.geteuid()
        and path.resolve(strict=True) == path
        and os.path.samestat(current, path.lstat())
    )
    _absent(fd, "last.ckpt")


def _file(fd, name, original, size, links):
    current = os.stat(name, dir_fd=fd, follow_symlinks=False)
    _require(
        os.path.samestat(original, current)
        and stat.S_ISREG(current.st_mode)
        and stat.S_IMODE(current.st_mode) == 0o600
        and current.st_uid == os.geteuid()
        and current.st_nlink == links
        and current.st_size == size
    )


def _write(fd, data):
    calls = pos = 0
    with memoryview(data) as view:
        while pos < len(view):
            n = os.write(fd, view[pos:])
            _require(type(n) is int and 0 < n <= len(view) - pos)
            pos += n
            calls += 1
    return calls


def _link(fd, temp, original, name):
    # Pin the source inode across the link call. Only the kernel-owned proc
    # descriptor link is followed, never a replacement of the temporary name.
    source = os.open(temp, os.O_PATH | os.O_NOFOLLOW, dir_fd=fd)
    try:
        _require(os.path.samestat(os.fstat(source), original))
        before = perf_counter_ns()
        os.link(f"/proc/self/fd/{source}", name, dst_dir_fd=fd, follow_symlinks=True)
        return perf_counter_ns() - before
    finally:
        os.close(source)


def _publish(path, fd, name, data, row, start):
    _directory(path, fd)
    _absent(fd, name)
    # Anchor mkstemp to the checked directory descriptor even if the path
    # moves. Subsequent name operations also use this descriptor exclusively.
    file, temporary = tempfile.mkstemp(prefix=".save-", dir=f"/proc/self/fd/{fd}")
    temp = os.path.basename(temporary)
    original = None
    try:
        try:
            original = os.fstat(file)
            _file(fd, temp, original, 0, 1)
            opened = perf_counter_ns()
            row["open_ns"] = opened - start
            row["write_calls"] = _write(file, data)
            written = perf_counter_ns()
            row["write_ns"] = written - opened
            os.fsync(file)
            synced = perf_counter_ns()
            row["sync_ns"] = synced - written
        finally:
            # A failed close must abort publication. Never retry a closed fd.
            os.close(file)
        row["close_ns"] = perf_counter_ns() - synced

        _directory(path, fd)
        _file(fd, temp, original, len(data), 1)
        row["link_ns"] = _link(fd, temp, original, name)
        _file(fd, name, original, len(data), 2)
        _file(fd, temp, original, len(data), 2)
        before = perf_counter_ns()
        os.unlink(temp, dir_fd=fd)
        temp = None
        row["unlink_ns"] = perf_counter_ns() - before
    finally:
        if temp is not None and original is not None:
            try:
                entry = os.stat(temp, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if os.path.samestat(original, entry):
                    os.unlink(temp, dir_fd=fd)

    before = perf_counter_ns()
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
            raise
        row["dir_synced"] = 0
    else:
        row["dir_synced"] = 1
    row["dir_sync_ns"] = perf_counter_ns() - before
    _directory(path, fd)
    _file(fd, name, original, len(data), 1)


def publish(directory, destination, data):
    """Publish nonempty bytes to a basename or exact absolute child path."""
    start = perf_counter_ns()
    path = Path(directory)
    name = Path(destination).name
    _require(
        type(data) is bytes
        and data
        and path.is_absolute()
        and path != path.parent
        and os.fspath(directory) == str(path)
        and os.fspath(destination) in (name, str(path / name))
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.=-]{0,199}\.ckpt", name)
        and ".." not in name
        and name != "last.ckpt"
    )
    row = dict(version=1, bytes=len(data))
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _publish(path, fd, name, data, row, start)
    finally:
        os.close(fd)
    row["total_ns"] = perf_counter_ns() - start
    # Charge metadata checks and residual bookkeeping to verification.
    row["verify_ns"] = row["total_ns"] - sum(row[k] for k in PHASES[:-1])
    return validate(row)
