"""Trainer-only Linux IPC probe for one unpinned multiprocessing DataLoader fetch.

    with measure(iterator) as row:
        batch = next(iterator)

Read row after exit. Durations are inclusive nanoseconds. Queue.get contains
poll, receive and unpickling. Unpickling contains DupFd.detach. The wire size
is the serialized message length and excludes tensor storage in shared memory.
No tensors, descriptors, queue contents or identities are retained.
"""

from contextlib import ExitStack, contextmanager
from functools import wraps
from multiprocessing import queues, resource_sharer
from threading import Lock, get_ident
from time import monotonic_ns, thread_time_ns
from unittest.mock import patch

_probe_lock = Lock()
_phases = ("queue", "poll", "recv", "unpickle", "detach", "refill")


@contextmanager
def measure(iterator):
    """Measure the calling thread only. Use an already constructed iterator."""
    queue = getattr(iterator, "_data_queue", None)
    if not isinstance(queue, queues.Queue) or queue is not getattr(
        iterator, "_worker_result_queue", None
    ):
        raise ValueError("Expected an unpinned multiprocessing DataLoader iterator")
    row = {k + suffix: 0 for k in _phases for suffix in ("_calls", "_ns")}
    row.update(wire_bytes=0, detach_max_ns=0)
    owner = get_ident()
    stage = None

    def timed(fn, name, parent=None):
        calls, ns = name + "_calls", name + "_ns"

        @wraps(fn)
        def call(*args, **kwargs):
            nonlocal stage
            # The two process-wide hooks ignore unrelated threads and calls
            # outside this particular queue's get/unpickle chain.
            if get_ident() != owner or stage != parent:
                return fn(*args, **kwargs)
            stage = name
            start = monotonic_ns()
            try:
                result = fn(*args, **kwargs)
                if name == "recv":
                    row["wire_bytes"] += len(result)
                return result
            finally:
                elapsed = monotonic_ns() - start
                stage = parent
                row[calls] += 1
                row[ns] += elapsed
                if name == "detach":
                    row["detach_max_ns"] = max(row["detach_max_ns"], elapsed)

        return call

    with ExitStack() as stack:
        # Overlapping process-wide patches could restore the wrong predecessor.
        if not _probe_lock.acquire(blocking=False):
            raise RuntimeError("A handoff probe is already active in this process")
        stack.callback(_probe_lock.release)
        for obj, attr, name, parent in (
            (queue, "get", "queue", None),
            (queue, "_poll", "poll", "queue"),
            (queue, "_recv_bytes", "recv", "queue"),
            (iterator, "_try_put_index", "refill", None),
            (queues._ForkingPickler, "loads", "unpickle", "queue"),
            (resource_sharer.DupFd, "detach", "detach", "unpickle"),
        ):
            hook = timed(getattr(obj, attr), name, parent)
            if name == "unpickle":
                hook = staticmethod(hook)
            stack.enter_context(patch.object(obj, attr, hook))
        cpu = thread_time_ns()
        start = monotonic_ns()
        try:
            yield row
        finally:
            row["elapsed_ns"] = monotonic_ns() - start
            row["thread_ns"] = thread_time_ns() - cpu
