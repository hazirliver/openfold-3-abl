"""Archive staging comparison inside the existing ordered replay.

Both processes load the same bounded source. Install the optional decoder
only after the candidate worker has initialized. Receipts contain no keys,
paths or array values. Availability of the library alone is not dispatch.
"""

import json
from functools import wraps
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns, process_time_ns

RANKS = range(8)
FIELDS = {
    f"{arm}_{field}"
    for arm in ("native", "fallback")
    for field in ("members", "input_bytes", "output_bytes", "ns")
}
ZERO = dict.fromkeys(FIELDS, 0)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent CPU ZIP replay")


def install(worker_id, *, original, folder, rank, side, stop, rss_folder=None):
    require(
        worker_id == 0
        and rank in RANKS
        and side in ("baseline", "candidate")
        and stop in (44, 200)
    )
    original(worker_id)
    if rss_folder is None:
        # The independent CPU replay stages standalone helpers.
        import zip_stream
    else:
        # The clean training snapshots use the pinned package in each side.
        import resource

        from scripts.openbind.profiling import zip_stream

    from openfold3.core.data.framework.single_datasets.base_of3 import BaseOF3Dataset

    reader = import_module("openfold3.core.data.io.sequence.msa")
    bounded = reader._BoundedArchive
    method = BaseOF3Dataset.create_msa_features
    require(zip_stream.stats() == ZERO)
    if side == "candidate":
        reader._BoundedArchive = zip_stream.wrap(bounded)
    elapsed = cpu = count = 0

    @wraps(method)
    def measure(*args, **kwargs):
        nonlocal elapsed, cpu, count
        t = perf_counter_ns()
        c = process_time_ns()
        result = method(*args, **kwargs)
        cpu += process_time_ns() - c
        elapsed += perf_counter_ns() - t
        count += 1
        if count in (20, 44, stop):
            receipt = dict(
                rank=rank,
                count=count,
                elapsed_ns=elapsed,
                cpu_ns=cpu,
                **zip_stream.stats(),
            )
            with (folder / f"{side}-{rank}-{count}.json").open("x") as f:
                json.dump(receipt, f, allow_nan=False)
        if count == stop:
            if rss_folder is not None:
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                require(type(peak) is int and peak > 0)
                with (rss_folder / f"{side}-{rank}.json").open("x") as f:
                    json.dump(dict(rank=rank, count=count, peak_kib=peak), f)
            # Prefix workers can prepare extra batches after the final draw.
            reader._BoundedArchive = bounded
            BaseOF3Dataset.create_msa_features = method
        return result

    BaseOF3Dataset.create_msa_features = measure


def summarize(folder, stop, *, candidate_folder=None):
    require(stop in (44, 200))
    points = sorted({20, 44, stop})
    sides = ("baseline", "candidate")
    folders = dict.fromkeys(sides, Path(folder))
    if candidate_folder is not None:
        folders["candidate"] = Path(candidate_folder)
        require(folders["baseline"].resolve() != folders["candidate"].resolve())
    for root in set(folders.values()):
        paths = {
            root / f"{side}-{rank}-{n}.json"
            for side in sides
            if folders[side] == root
            for rank in RANKS
            for n in points
        }
        require(
            root.is_dir() and not root.is_symlink() and set(root.iterdir()) == paths
        )
    columns = FIELDS | {"elapsed_ns", "cpu_ns"}
    windows = {}
    for side in sides:
        rows = {n: [] for n in points}
        for rank in RANKS:
            previous = {}
            for n in points:
                path = folders[side] / f"{side}-{rank}-{n}.json"
                require(path.is_file() and not path.is_symlink())
                row = json.loads(path.read_bytes())
                require(
                    row.keys() == columns | {"rank", "count"}
                    and all(type(v) is int and v >= 0 for v in row.values())
                    and (row["rank"], row["count"]) == (rank, n)
                    and all(row[k] >= previous.get(k, 0) for k in columns)
                    and row["elapsed_ns"] > previous.get("elapsed_ns", 0)
                    and row["cpu_ns"] > previous.get("cpu_ns", 0)
                    and (side == "candidate" or all(row[k] == 0 for k in FIELDS))
                )
                delta = {k: row[k] - previous.get(k, 0) for k in columns}
                for arm in ("native", "fallback"):
                    if delta[f"{arm}_members"] == 0:
                        require(all(delta[k] == 0 for k in FIELDS if k.startswith(arm)))
                require(
                    delta["native_ns"] + delta["fallback_ns"] <= delta["elapsed_ns"]
                )
                rows[n].append(row)
                previous = row
        for lo, hi in sorted({(0, stop), (20, 44), (20, stop)}):
            selected = [
                {
                    key: rows[hi][rank][key] - (rows[lo][rank][key] if lo else 0)
                    for key in columns
                }
                for rank in RANKS
            ]
            total = {key: sum(r[key] for r in selected) for key in sorted(columns)}
            if side == "candidate":
                require(
                    all(
                        r["native_members"] > 0
                        and r["native_ns"] > 0
                        and r["native_input_bytes"] > 0
                        and r["native_output_bytes"] > 0
                        for r in selected
                    )
                )
            windows.setdefault(f"{201 + lo}_{200 + hi}", {})[side] = dict(
                total=total,
                elapsed_s_by_rank=[r["elapsed_ns"] / 1e9 for r in selected],
                cpu_s_by_rank=[r["cpu_ns"] / 1e9 for r in selected],
            )
    return windows
