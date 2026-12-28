"""Speculative, single-draw ZIP inflation on one CPU helper thread.

Use `with Overlap(ordered_paths) as ctx` around independent work and the
ordinary reader. Inside the scope use `ctx.wrap(_BoundedArchive)(npz.zip)`.
Only local immutable files read once in central-directory order are intended.
The helper never parses arrays. The caller retains all normal open, NumPy
and error handling. Only an eligible prefix is staged. A stale or unexpected
request abandons the remaining plan. For a synchronous wide decoder control
use `ctx.wrap(_BoundedArchive, wide=True)` so misses use that same decoder.

The budget counts cumulative payload reservations, including failed inflates.
It excludes reader-owned allocations and ZIP metadata. Service is elapsed
helper time, wait is time blocked on missing results or cancellation and
cleanup includes the final join. These intervals may overlap.
"""

import io
import os
import stat
import threading
import zipfile
from contextlib import contextmanager
from queue import Empty, SimpleQueue
from time import perf_counter_ns

if __package__:
    from scripts.openbind.profiling import zip_stream as zs
else:
    import zip_stream as zs

LIMIT = 768 << 20
COUNTERS = (
    "hits",
    "fallback",
    "errors",
    "staged",
    "over_budget",
    "input_bytes",
    "output_bytes",
    "service_ns",
    "wait_ns",
    "cleanup_ns",
)


def _stamp(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Expected a regular archive")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _key(info):
    return (
        info.filename,
        info.header_offset,
        info.compress_type,
        info.flag_bits,
        info.compress_size,
        info.file_size,
        info.CRC,
    )


class Overlap:
    def __init__(self, paths, budget=LIMIT):
        if type(budget) is not int or not 0 <= budget <= LIMIT:
            raise ValueError("Invalid ZIP staging budget")
        if isinstance(paths, (str, bytes, os.PathLike)):
            raise TypeError("Expected an ordered sequence of paths")
        self._paths = tuple(os.path.abspath(os.fsdecode(p)) for p in paths)
        self._remaining = budget
        self._counts = dict.fromkeys(COUNTERS, 0)
        self._stop = threading.Event()
        self._queue = SimpleQueue()
        self._thread = None
        self._start = 0
        self._used = False

    def stats(self):
        return self._counts.copy()

    def before(self, ns):
        """After exit, count helper service before a perf_counter_ns deadline."""
        return min(self._counts["service_ns"], max(0, ns - self._start))

    def __enter__(self):
        if self._used:
            raise RuntimeError("ZIP staging is single-use")
        self._used = True
        if self._paths and self._remaining:
            try:
                # Load NumPy here so its initialization stays on the caller.
                __import__("numpy")
                thread = threading.Thread(target=self._produce)
                thread.start()
                self._thread = thread
            except Exception:
                self._counts["errors"] += 1
        return self

    def __exit__(self, *_):
        start = perf_counter_ns()
        self._cancel()
        self._counts["cleanup_ns"] = perf_counter_ns() - start

    def _cancel(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._queue = SimpleQueue()  # Drop every unused allocation.

    def _inflate(self, archive, source, info):
        size = info.compress_size + info.file_size
        if size > self._remaining:
            self._counts["over_budget"] += 1
            return None
        with archive.open(info) as member:
            lib = zs._decoder(source, member, info)
            if lib is None:
                return None
            self._remaining -= size
            self._counts["input_bytes"] += info.compress_size
            self._counts["output_bytes"] += info.file_size
            data = zs._inflate(lib, source[0], member._orig_compress_start, info)
            self._counts["staged"] += 1
            return data

    def _produce(self):
        self._start = perf_counter_ns()
        try:
            for path in self._paths:
                if self._stop.is_set():
                    return
                stamp = _stamp(os.stat(path, follow_symlinks=False))
                with zipfile.ZipFile(path) as archive:
                    source = zs._source(archive)
                    if source is None or _stamp(os.fstat(source[0])) != stamp:
                        return
                    for info in archive.infolist():
                        if self._stop.is_set():
                            return
                        data = self._inflate(archive, source, info)
                        if data is None:
                            return
                        self._queue.put((path, stamp, _key(info), data))
                        del data
        except Exception:
            # No exception object or traceback crosses the worker boundary.
            self._counts["errors"] += 1
        finally:
            self._counts["service_ns"] = perf_counter_ns() - self._start
            self._queue.put(None)

    def _next(self):
        try:
            return self._queue.get_nowait()
        except Empty:
            start = perf_counter_ns()
            item = self._queue.get()
            self._counts["wait_ns"] += perf_counter_ns() - start
            return item

    def _take(self, archive, name):
        if not self._thread or self._stop.is_set():
            return None
        try:
            item = self._next()
            if item is not None:
                path, stamp, key, data = item
                info = (
                    name if isinstance(name, zipfile.ZipInfo) else archive.getinfo(name)
                )
                if (
                    archive.mode == "r"
                    and info is archive.getinfo(info.filename)
                    and key == _key(info)
                    and path == os.path.abspath(os.fsdecode(archive.filename))
                    and stamp == _stamp(os.fstat(archive.fp.fileno()))
                    and stamp == _stamp(os.stat(path, follow_symlinks=False))
                ):
                    return data
        except Exception:
            self._counts["errors"] += 1
        start = perf_counter_ns()
        self._cancel()
        self._counts["wait_ns"] += perf_counter_ns() - start
        return None

    def wrap(self, base, *, wide=False):
        scope = self
        fallback = zs.wrap(base) if wide else base

        class Reader(fallback):
            def __init__(self, archive):
                super().__init__(archive)
                self._overlap_archive = archive

            @contextmanager
            def open(self, name, *args, **kwargs):
                data = scope._take(self._overlap_archive, name)
                if data is None:
                    with super().open(name, *args, **kwargs) as original:
                        scope._counts["fallback"] += 1
                        yield original
                else:
                    # Keep ZipFile.open's name and overlap checks on hits.
                    with zs._Buffer(data) as raw, io.BufferedReader(raw) as stream:
                        del data
                        with base.open(self, name, *args, **kwargs):
                            scope._counts["hits"] += 1
                            yield stream

        return Reader
