"""Measure ordered two-worker service with the audited single-worker RNG path.

One CPU-only replay on the two late ranks. The control records process RNG
state in memory just before fetching each draw. Each trial worker restores
the matching state. The producer, collator, audit, end state, tensor bytes,
order, and restored loader generator must all agree. The capture cost is
real. This is an experiment with advance knowledge, not a deployable loader.
"""

import hashlib
import json
import os
import random
import resource
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

STEPS = 200
RANKS = (2, 3)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def snapshot():
    """Use plain values so serialization does not create shared tensor handles."""
    import numpy as np
    import torch

    kind, keys, pos, flag, cached = np.random.get_state()
    return (
        random.getstate(),
        (kind, keys.tobytes(), pos, flag, cached),
        torch.get_rng_state().numpy().tobytes(),
    )


def restore(state):
    import numpy as np
    import torch

    py, legacy, cpu = state
    kind, keys, pos, flag, cached = legacy
    random.setstate(py)
    np.random.set_state((kind, np.frombuffer(keys, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(torch.frombuffer(bytearray(cpu), dtype=torch.uint8))


@dataclass
class Source:
    dataset: object
    tape: tuple | None

    def __getitem__(self, key):
        ordinal, index = key
        if self.tape is not None:
            restore(self.tape[ordinal])
        initial = snapshot()
        start = perf_counter_ns()
        return ordinal, initial, start, self.dataset[index]


@dataclass
class Collator:
    collate: object

    def __call__(self, samples):
        from torch.utils.data import get_worker_info

        ((ordinal, initial, start, sample),) = samples
        data = self.collate([sample])
        elapsed = perf_counter_ns() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (ordinal, initial, snapshot(), get_worker_info().id, elapsed, rss, data)


@dataclass
class Native:
    original: object

    def __call__(self, worker):
        from openfold3.core.data.io.sequence import msa
        from scripts.openbind.profiling import zip_stream

        self.original(worker)
        msa._BoundedArchive = zip_stream.wrap(msa._BoundedArchive)


def loader(base, order, states, *, native=True):
    from torch.utils.data import DataLoader

    workers = 1 if states is None else 2
    require(
        states is None or len(order) == len(states),
        "Incomplete draw state",
    )
    return DataLoader(
        dataset=Source(base.dataset, states),
        batch_size=1,
        sampler=tuple(enumerate(order)),
        prefetch_factor=12 // workers,
        num_workers=workers,
        generator=base.generator,
        worker_init_fn=Native(base.worker_init_fn) if native else base.worker_init_fn,
        collate_fn=Collator(base.collate_fn),
        multiprocessing_context=base.multiprocessing_context,
        in_order=True,
    )


def replay(base, order, inspect, *, native=True):
    """Compare both arms, dropping all private records before returning."""
    initial = base.generator.get_state()
    reference, stats = [], []
    for workers in (1, 2):
        base.generator.set_state(initial)
        tape = None if workers == 1 else tuple(r[0] for r in reference)
        source = loader(base, order, tape, native=native)
        begin = perf_counter_ns()
        peaks = [0] * workers
        ready, service = [], []
        free = shutil.disk_usage("/dev/shm").free
        for i, (ordinal, before, after, worker, cost, peak, batch) in enumerate(source):
            ready.append(perf_counter_ns() - begin)
            require(i == ordinal and worker == i % workers, "Worker ordering drift")
            peaks[worker] = max(peaks[worker], peak)
            service.append(cost)
            free = min(free, shutil.disk_usage("/dev/shm").free)
            receipt = before, after, inspect(batch, i)
            if workers == 1:
                reference.append(receipt)
            else:
                require(receipt == reference[i], f"RNG or tensor drift on draw {i}")
            del batch
        require(len(ready) == len(order) and min(peaks) > 0, "Short replay")
        state = base.generator.get_state().numpy().tobytes()
        if workers == 1:
            end = state
        else:
            require(state == end, "Loader generator drift")
        stats.append(
            dict(
                workers=workers,
                depth=12,
                elapsed_ns=perf_counter_ns() - begin,
                ready_ns=ready,
                service_ns=service,
                max_rss_kib=peaks,
                min_shm_bytes=free,
                draws=len(ready),
            )
        )
    return stats


def run(root, rank):
    import torch
    from audit_loader import build_loader, inspect_batch
    from prefetch_parity import fingerprint

    stage = Path(os.environ["STAGE"])
    require(rank in RANKS and not torch.cuda.is_available(), "Expected CPU rank")
    parent = stage / "runs" / os.environ["PARENT"]
    name = f"rank-{rank:05d}"
    state = torch.load(
        parent / "replay/epoch-00001" / (name + ".pt"),
        map_location="cpu",
        weights_only=True,
    )
    require(
        state["identity"]
        == dict(
            format=1,
            rank=rank,
            world_size=8,
            epoch=1,
            step=200,
            data_seed=42,
            workers=1,
            batch_size=1,
            epoch_len=1600,
            device="cuda",
        ),
        "Wrong parent",
    )
    audit = stage / os.environ["AUDIT_384"] / (name + ".jsonl")
    rows = [json.loads(line) for line in audit.read_bytes().splitlines()]
    require(len(rows) == 2 * STEPS, "Short audit")
    work = root / name
    work.mkdir()
    base = build_loader(stage, work, 384, rank)
    require(base.prefetch_factor == 12 and base.in_order, "Different loader")
    base.generator.set_state(state["loader"])
    base.sampler.set_epoch(1)
    order = list(base.sampler)
    require(len(order) == STEPS, "Incomplete sampler")
    table = base.sampler.datasets[0].datapoint_cache

    def inspect(batch, i):
        ds, index = order[i]
        result = inspect_batch(batch, table.iloc[index], 384)
        result.update(rank=rank, epoch=1, batch_idx=i, datapoint_index=index)
        require(ds == 0 and result == rows[STEPS + i], f"Audit drift on draw {i}")
        return fingerprint(batch)

    records = replay(base, order, inspect)
    with (root / (name + ".json")).open("x") as output:
        json.dump(dict(rank=rank, records=records), output, allow_nan=False)


def collect(root):
    jobs = []
    for rank in RANKS:
        data = json.loads((root / f"rank-{rank:05d}.json").read_bytes())
        require(data["rank"] == rank and len(data["records"]) == 2, "Wrong rank")
        for workers, row in enumerate(data["records"], 1):
            times = row["ready_ns"]
            require(
                row["workers"] == workers
                and row["depth"] == 12
                and row["draws"] == len(times) == len(row["service_ns"]) == STEPS
                and 0 < min(times) < max(times) < row["elapsed_ns"]
                and all(a < b for a, b in zip(times, times[1:]))
                and min(row["service_ns"]) > 0
                and len(row["max_rss_kib"]) == workers
                and min(row["max_rss_kib"]) > 0,
                "Invalid service clocks",
            )
        jobs.append(data)
    print(
        json.dumps(
            dict(
                job=int(os.environ["SLURM_JOB_ID"]),
                ranks=jobs,
                manifest=hashlib.sha256(
                    (
                        Path(os.environ["SLURM_SUBMIT_DIR"]) / "inputs.sha256"
                    ).read_bytes()
                ).hexdigest(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    import sys

    directory = Path(sys.argv[2])
    if sys.argv[1] == "run":
        run(directory, RANKS[int(os.environ["SLURM_PROCID"])])
    else:
        require(sys.argv[1] == "collect", "Unknown mode")
        collect(directory)
