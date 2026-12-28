"""One CPU worker per late rank, with a byte-bounded read-only member cache.

On a hit, run the original decoder separately and require byte equality before
serving the cached allocation. Timings cover the lookup and decoder only.
The caller still pays all parsing and tensor assembly costs.
"""

import hashlib
import json
import os
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import ordered_cpu as pool
else:
    import ordered_cpu as pool

LIMIT = 2 * 1024**3
require = pool.require


def key(fd, offset, info):
    stat = os.fstat(fd)
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        offset,
        info.compress_size,
        info.file_size,
        info.CRC,
    )


class ShadowCache:
    def __init__(self, decoder, limit):
        self.decode = decoder
        self.limit = limit
        self.used = 0
        self.items = OrderedDict()
        self.stats = Counter()

    def __call__(self, lib, fd, offset, info):
        import numpy as np

        start = perf_counter_ns()
        token = key(fd, offset, info)
        cached = self.items.get(token)
        if cached is not None:
            self.items.move_to_end(token)
        lookup = perf_counter_ns() - start
        before = perf_counter_ns()
        data = self.decode(lib, fd, offset, info)
        elapsed = perf_counter_ns() - before
        require(token == key(fd, offset, info), "Changed file during read")
        require(data.nbytes == info.file_size and data.dtype == np.uint8, "Bad payload")
        self.stats["decoded_ns"] += elapsed
        self.stats["lookup_ns"] += lookup
        self.stats["members"] += 1
        if cached is not None:
            require(
                not cached.flags.writeable and np.array_equal(data, cached),
                "Bad cache hit",
            )
            self.stats["checked_hits"] += 1
            self.stats["matched_bytes"] += data.nbytes
            self.stats["hit_decode_ns"] += elapsed
            return cached
        start = perf_counter_ns()
        if data.nbytes <= self.limit:
            while self.used + data.nbytes > self.limit:
                self.used -= self.items.popitem(last=False)[1].nbytes
                self.stats["evictions"] += 1
            data.setflags(write=False)
            self.items[token] = data
            self.used += data.nbytes
        self.stats["insert_ns"] += perf_counter_ns() - start
        return data


@dataclass
class Init:
    original: object

    def __call__(self, i):
        from scripts.openbind.profiling import zip_stream

        pool.Native(self.original)(i)
        zip_stream._inflate = ShadowCache(zip_stream._inflate, LIMIT)


@dataclass
class Record:
    collate: object

    def __call__(self, samples):
        from scripts.openbind.profiling import zip_stream

        result = pool.Collator(self.collate)(samples)
        cache = zip_stream._inflate
        current = dict(cache.stats)
        cache.stats.clear()
        return result, current, cache.used


def replay(base, order, inspect):
    from torch.utils.data import DataLoader

    source = DataLoader(
        dataset=pool.Source(base.dataset, None),
        batch_size=1,
        sampler=tuple(enumerate(order)),
        prefetch_factor=12,
        num_workers=1,
        generator=base.generator,
        worker_init_fn=Init(base.worker_init_fn),
        collate_fn=Record(base.collate_fn),
        multiprocessing_context=base.multiprocessing_context,
        in_order=True,
    )
    results = []
    for i, (row, meters, used) in enumerate(source):
        ordinal, _, _, worker, cost, rss, batch = row
        require(i == ordinal and worker == 0, "Wrong draw")
        inspect(batch, i)
        results.append(dict(meters=meters, used_bytes=used, cost_ns=cost, rss_kib=rss))
        del row, batch
    require(len(results) == pool.STEPS, "Incomplete pass")
    return results


def summarize(rows):
    require(len(rows) == pool.STEPS, "Incomplete CPU replay")
    for row in rows:
        counts = Counter(row["meters"])
        require(
            0 <= row["used_bytes"] <= LIMIT and row["rss_kib"] > 0, "Bad memory count"
        )
        require(all(type(v) is int and v >= 0 for v in counts.values()), "Bad count")
        require(
            0 <= counts["checked_hits"] <= counts["members"]
            and bool(counts["checked_hits"]) == bool(counts["matched_bytes"])
            and counts["hit_decode_ns"] <= counts["decoded_ns"] <= row["cost_ns"],
            "Bad hit evidence",
        )

    def window(sample):
        totals = Counter()
        for r in sample:
            totals.update(r["meters"])
        return dict(
            draws=len(sample),
            members=totals["members"],
            hits=totals["checked_hits"],
            checked_bytes=totals["matched_bytes"],
            evictions=totals["evictions"],
            decode_s=totals["decoded_ns"] / 1e9,
            hit_decode_s=totals["hit_decode_ns"] / 1e9,
            lookup_and_insert_s=(totals["lookup_ns"] + totals["insert_ns"]) / 1e9,
            peak_payload_mib=max(t["used_bytes"] for t in sample) / 2**20,
            peak_rss_mib=max(t["rss_kib"] for t in sample) / 1024,
        )

    return dict(
        all=window(rows),
        timed=window(rows[20:]),
        timed_hit_decode_ns=[x["meters"].get("hit_decode_ns", 0) for x in rows[20:]],
    )


def collect(root):
    result = []
    for rank in pool.RANKS:
        data = json.loads((root / f"rank-{rank:05d}.json").read_bytes())
        require(data["rank"] == rank, "Wrong rank")
        result.append(dict(rank=rank, **summarize(data["records"])))
    receipt = Path(os.environ["SLURM_SUBMIT_DIR"]) / "inputs.sha256"
    print(
        json.dumps(
            dict(
                job=int(os.environ["SLURM_JOB_ID"]),
                limit_bytes=LIMIT,
                manifest=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                ranks=result,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "run":
        with patch.object(pool, "replay", replay):
            pool.run(root, pool.RANKS[int(os.environ["SLURM_PROCID"])])
    else:
        require(sys.argv[1] == "collect", "Unknown mode")
        collect(root)
