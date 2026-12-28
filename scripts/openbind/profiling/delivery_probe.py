"""Diagnostic clocks for the ordered, one-worker, depth-12 data path.

Use only in a private instrumented replay. The forkserver worker and rank
share a host monotonic clock. Save no sample identifiers, features or paths.
The receiver uses PyTorch's pin thread to transfer handles, without pinning.
"""

import gc
import json
import os
import resource
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns as clock
from time import process_time_ns
from types import SimpleNamespace
from unittest.mock import patch

FEATURES = ("structure", "msa", "template", "loss")
STEPS = 200
DEPTH = 12


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False)


def _resources():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux /proc field 39. The comm field can contain spaces and parentheses.
    cpu = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[36])
    shm = os.statvfs("/dev/shm")
    return dict(
        cpu=cpu,
        affinity=len(os.sched_getaffinity(0)),
        peak_kib=usage.ru_maxrss,
        minor=usage.ru_minflt,
        major=usage.ru_majflt,
        involuntary=usage.ru_nivcsw,
        voluntary=usage.ru_nvcsw,
        shm_free=shm.f_bavail * shm.f_frsize,
    )


class Producer:
    """Bind one draw to its collation, including retries in feature totals."""

    def __init__(self, stats):
        self.stats = stats
        self.rows = []
        self.active = None
        self.gc_start = None

    def collection(self, phase, info):
        if phase == "start":
            self.gc_start = clock()
        elif self.active is not None and self.gc_start is not None:
            self.active["gc_ns"] += clock() - self.gc_start
            self.gc_start = None

    def timed(self, method, name):
        @wraps(method)
        def stage(*args, **kwargs):
            row = self.active
            _check(row is not None, "Feature outside a draw")
            start = clock()
            try:
                return method(*args, **kwargs)
            finally:
                row[name + "_ns"] += clock() - start
                row[name + "_calls"] += 1

        return stage

    def getitem(self, method):
        @wraps(method)
        def sample(*args, **kwargs):
            _check(self.active is None, "Expected one draw per collation")
            row = self.active = dict(
                ordinal=len(self.rows) + 1,
                before=_resources(),
                archive=self.stats(),
                gc_ns=0,
                cpu_start=process_time_ns(),
            )
            for name in FEATURES:
                row[name + "_ns"] = row[name + "_calls"] = 0
            row["start"] = clock()
            result = method(*args, **kwargs)
            row["sampled"] = clock()
            return result

        return sample

    def collate(self, method, publish):
        @wraps(method)
        def batch(*args, **kwargs):
            row = self.active
            _check(row is not None, "Collation without draw")
            row["collate"] = clock()
            result = method(*args, **kwargs)
            row["done"] = clock()
            row["cpu_ns"] = process_time_ns() - row.pop("cpu_start")
            self.active = None
            row["after"] = _resources()
            row["archive"] = {k: v - row["archive"][k] for k, v in self.stats().items()}
            _check(result.ordinal == row["ordinal"], "Out-of-order envelope")
            self.rows.append(row)
            if result.ordinal == STEPS:
                publish(self.rows)
            return result

        return batch


def install(worker_id, **options):
    """The picklable initializer executes inside the fresh forkserver child."""
    from openfold3.core.data.framework.data_module import SamplerDataset
    from openfold3.core.data.framework.single_datasets.base_of3 import BaseOF3Dataset
    from scripts.openbind.profiling import queue_thread, zip_replay, zip_stream

    zip_replay.install(worker_id, **options)
    _check(options["stop"] == STEPS and worker_id == 0, "Wrong producer schedule")
    output = options["folder"].parent / f"rank-{options['rank']}/producer.json"
    probe = Producer(zip_stream.stats)
    gc.callbacks.append(probe.collection)
    # These class methods live for this single, nonpersistent worker's epoch.
    for name in FEATURES:
        key = f"create_{name}_features"
        setattr(BaseOF3Dataset, key, probe.timed(getattr(BaseOF3Dataset, key), name))
    SamplerDataset.__getitem__ = probe.getitem(SamplerDataset.__getitem__)
    cls = queue_thread._Collate
    cls.__call__ = probe.collate(cls.__call__, lambda rows: _write(output, rows))


class Consumer:
    def __init__(self):
        self.sent = []
        self.ready = []
        self.requests = []
        self.transfers = []
        self.events = []

    def submit(self, method):
        @wraps(method)
        def send(iterator):
            index = iterator._send_idx
            start = clock()
            result = method(iterator)
            if iterator._send_idx != index:
                _check(
                    iterator._send_idx == index + 1 == len(self.sent) + 1,
                    "Unexpected loader index",
                )
                self.sent.append((start, clock()))
            return result

        return send

    def envelope(self, method):
        @wraps(method)
        def receive(envelope):
            result = method(envelope)
            self.ready.append((result.ordinal, result.ready_ns))
            return result

        return receive

    def fetch(self, method):
        @wraps(method)
        def take(check, *args, **kwargs):
            result = method(check, *args, **kwargs)
            self.requests.append(check.draws[-1].copy())
            return result

        return take

    def transfer(self, method):
        @wraps(method)
        def copy(module, batch, device, dataloader_idx):
            import torch

            _check(device.type == "cuda", "Expected GPU transfer")
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            stream = torch.cuda.current_stream(device)
            events[0].record(stream)
            begin = clock()
            result = method(module, batch, device, dataloader_idx)
            end = clock()
            events[1].record(stream)
            self.events.append(events)
            self.transfers.append((begin, end))
            return result

        return copy

    def report(self):
        columns = self.sent, self.ready, self.requests, self.transfers, self.events
        _check(all(len(v) == STEPS for v in columns), "Incomplete delivery clocks")
        rows = []
        for i, (sent, ready, draw, transfer, events) in enumerate(
            zip(*columns, strict=True), 1
        ):
            _check(i == ready[0] == draw["ordinal"], "Delivery order mismatch")
            request = ready[1] - draw["ready_minus_request_ns"]
            # Resolve only after training. No per-batch device synchronization.
            events[1].synchronize()
            rows.append(
                dict(
                    ordinal=i,
                    submit=sent[0],
                    submitted=sent[1],
                    ready=ready[1],
                    request=request,
                    received=request + draw["wait_ns"],
                    cpu_unpinned=draw["cpu_unpinned"],
                    transfer=transfer[0],
                    transferred=transfer[1],
                    transfer_stream_ms=events[0].elapsed_time(events[1]),
                )
            )
        return rows


@contextmanager
def instrument(worker, directory):
    """Install clocks before trainer setup and restore every rank-side method."""
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

    from openfold3.core.data.framework.data_module import DataModule
    from scripts.openbind.profiling import queue_thread

    consumer = Consumer()
    with ExitStack() as stack:
        hooks = (
            (_MultiProcessingDataLoaderIter, "_try_put_index", consumer.submit),
            (queue_thread._Envelope, "pin_memory", consumer.envelope),
            (queue_thread._Check, "fetch", consumer.fetch),
            (DataModule, "transfer_batch_to_device", consumer.transfer),
        )
        # The real ZIP initializer still runs once inside install().
        stack.enter_context(
            patch.object(
                worker,
                "zip_replay",
                SimpleNamespace(install=install, RANKS=worker.zip_replay.RANKS),
            )
        )
        for cls, name, wrap in hooks:
            stack.enter_context(patch.object(cls, name, wrap(getattr(cls, name))))
        yield
    _write(directory / "consumer.json", consumer.report())
