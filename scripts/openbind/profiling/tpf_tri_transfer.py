"""Round-trip one private multiplication build within the current allocation."""


def transfer(cold, destination, pinned, hashes, end, storage):
    """Embed in the restore worker. Only the builder supplies names, sizes and pins."""
    import os
    import stat
    import tempfile
    from contextlib import ExitStack
    from pathlib import Path
    from time import perf_counter

    require = cold._require
    keys = ("input", "output", "manifest")
    cold._timeout(end, 60)
    start = perf_counter()
    storage = cold.builder._private(storage)
    cold._hashes(hashes)
    require(
        type(pinned) is dict
        and pinned.keys() == cold.FILES.keys() == set(keys)
        and all(type(v) is bytes and 0 < len(v) <= 2**29 for v in pinned.values())
        and all(
            name and Path(name).name == name and name != ".."
            for name in cold.FILES.values()
        )
        and cold._digest(pinned) == hashes
    )
    size = sum(map(len, pinned.values()))
    # TemporaryFile uses an unnamed inode or unlinks the file at creation.
    # Check the descriptor before writing any build bytes to this filesystem.
    with tempfile.TemporaryFile(mode="w+b", dir=storage) as stream:
        info = os.fstat(stream.fileno())
        require(
            stat.S_ISREG(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_uid == os.getuid()
            and info.st_nlink == info.st_size == 0
        )
        for key in keys:
            require(stream.write(pinned[key]) == len(pinned[key]))
        stream.flush()
        os.fsync(stream.fileno())
        written = perf_counter()
        cold._timeout(end, 60)
        synced = os.fstat(stream.fileno())
        require(
            os.path.samestat(info, synced)
            and synced.st_nlink == 0
            and synced.st_size == size
        )
        require(stream.seek(0) == 0)
        received = {k: stream.read(len(pinned[k])) for k in keys}
        require(stream.read(1) == b"" and received == pinned)

    # Reconstruct only from the readback. Never import from the transport.
    cold._timeout(end, 60)
    destination = cold.builder._private(destination)
    require(destination != storage and not any(destination.iterdir()))
    with ExitStack() as rollback:
        for key in keys:
            path = destination / cold.FILES[key]
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(path, flags, 0o400), "wb") as local:
                rollback.callback(path.unlink, missing_ok=True)
                require(local.write(received[key]) == len(received[key]))
        require(cold._snapshot(destination, hashes) == pinned)
        cold._inspect(destination, end)
        cold._timeout(end, 60)
        rollback.pop_all()
    return dict(write_s=written - start, read_s=perf_counter() - written, bytes=size)
