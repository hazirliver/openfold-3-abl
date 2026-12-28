"""Locate time between checkpoint publication and srun exit on completed jobs.

Pipe `python3 -BS job_boundaries.py --emit-reader` into `python3 -BS - ROLE
KEY JOB ...` in the original private campaign. Supply one complete job group.

Metrics are last written by on_train_end. Where present, the resource receipt
is written after the rank driver returns, even though the last resource values
were sampled at step 400. Use the latest writer across ranks at each boundary.
Signed durations are estimates subject to filesystem clocks and write delays.
The one-second ordering check describes marker resolution only.
"""

import calendar
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from textwrap import indent


def emit_reader():
    """Bundle the existing checks without a remote import or a second CLI."""
    here = Path(__file__)
    code = here.with_name("job_overhead.py").read_text()
    body, sep, _ = code.partition('\nif __name__ == "__main__":')
    if not sep:
        raise ValueError("Unexpected overhead reader")
    print("def _embedded():")
    print(indent(body, "    "))
    print("    from types import SimpleNamespace")
    print("    return SimpleNamespace(**locals())")
    print(here.read_text())


if embedded := globals().get("_embedded"):
    overhead = embedded()
elif __name__ == "__main__" and sys.argv[1:] == ["--emit-reader"]:
    emit_reader()
    sys.exit(0)
else:
    from scripts.openbind.profiling import job_overhead as overhead

require = overhead.require
GROUPS = (
    {9343, 9344, 9345},
    {9357, 9358},
    {9368},
    {9392, 9393},
    {9409, 9410},
    {9418, 9419},
)
SNAPSHOTS = {9357, 9358, 9409, 9410}


def same(a, b):
    return type(a) in (int, float) and math.isclose(a, b, abs_tol=1e-6, rel_tol=0)


def metrics(path, gpu, rank, world):
    """Reconcile all step durations on the local observer's monotonic clock."""
    sensor = json.loads(overhead.read(gpu))
    times = [t for _, t in sensor["bounds"]]
    events = [json.loads(line) for line in overhead.read(path).splitlines()]
    require(
        len(events) == 203
        and all(type(e["rank"]) is int and e["rank"] == rank for e in events)
    )
    start, *updates, epoch, end = events
    require(
        start["event"] == "start"
        and start["world_size"] == world
        and start["device_assignment"] == sensor["device"]
        and start["step"] == 200
        and start["epoch"] == epoch["epoch"] == 1
        and epoch["event"] == "epoch_end"
        and epoch["timed_updates"] == 180
        and same(epoch["timed_seconds"], times[-1] - times[20])
        and end["event"] == "end"
        and end["step"] == epoch["step"] == 400
    )
    first = updates[0]
    delay = first["elapsed_seconds"] - first["seconds"]
    require(0 <= delay <= times[0] - sensor["samples"][0]["t"] + 1e-6)
    for i, e in enumerate(updates, 1):
        require(
            e["event"] == "update"
            and e["epoch"] == 1
            and e["step"] == 200 + i
            and e["local_step"] == i
            and e["finite"] is True
            and same(e["seconds"], times[i] - times[i - 1])
            and same(e["elapsed_seconds"], times[i] - times[0] + delay)
        )
    return delay, path.stat().st_mtime


def snapshot(path):
    rows = json.loads(overhead.read(path))
    require(
        type(rows) is list
        and [r["step"] for r in rows] == [201, 220, 400]
        and all(
            all(type(v) is int for v in r.values())
            and r["fds"] > 0
            and (r["fd_limit"] == -1 or r["fds"] < r["fd_limit"])
            and 0 < r["shared_free"] <= r["shared_total"]
            and r["peak_kib"] > 0
            for r in rows
        )
    )
    return path.stat().st_mtime


def boundaries(root, side, key, row):
    world = row["observation"]["ranks"]
    folder = Path(overhead.read(root / side / "plan" / key).strip())
    run = Path(overhead.read(folder / "run").strip())
    stamps = [
        calendar.timegm(datetime.fromisoformat(line[:-1]).timetuple())
        for line in overhead.read(folder / "job.log", 2**27).splitlines()
        if re.fullmatch(overhead.ISO + "Z", line)
    ]
    _, begin, finish, _ = stamps
    require(finish - begin == row["rank_s"])
    target = overhead.checkpoint_mtime(run)
    link = run / "checkpoints/last.ckpt"
    require(target is not None and link.is_symlink())
    publication = link.lstat().st_mtime
    name = f"{side}-{key}" if key.startswith("clean-") else key
    sensors = root / "observations" / name
    directory = run / "metrics"
    files = [directory / f"rank-{r:05d}.jsonl" for r in range(world)]
    require(sorted(directory.glob("rank-*")) == files)
    delays, ends = zip(
        *(
            metrics(p, sensors / f"gpu-{r:05d}.json", r, world)
            for r, p in enumerate(files)
        )
    )
    snapshots = [
        folder / f"rank-{r}/resource-check.json"
        for r in range(world)
        if row["job"] in SNAPSHOTS
    ]
    require(set(folder.glob("rank-*/resource-check.json")) == set(snapshots))
    resources = [snapshot(p) for p in snapshots]
    out = dict(
        min_train_start_to_epoch_s=min(delays),
        max_train_start_to_epoch_s=max(delays),
        checkpoint_to_link_s=publication - target,
        link_to_metrics_s=max(ends) - publication,
        metrics_skew_s=overhead.span(ends),
        metrics_to_srun_end_s=finish - max(ends),
        snapshots=len(resources),
    )
    # Check all rank-local chains. The slowest writer may differ by phase.
    last_monitor = max(p.stat().st_mtime for p in sensors.glob("gpu-*.json"))
    gaps = [target - last_monitor, publication - target, min(ends) - publication]
    if resources:
        out.update(
            metrics_to_snapshot_s=max(resources) - max(ends),
            snapshot_to_srun_end_s=finish - max(resources),
            snapshot_skew_s=overhead.span(resources),
        )
        gaps.extend(b - a for a, b in zip(ends, resources))
    gaps.append(finish - max(resources or ends))
    out.update(
        ordered=int(min(gaps) >= 0),
        within_resolution=int(min(gaps) >= -row["observation"]["marker_resolution_s"]),
    )
    return out


def extract(root, requests):
    root = Path(root).absolute()
    require({j for _, _, j in requests} in GROUPS)
    result = overhead.extract(root, requests, observe=True)
    for (side, key, _), row in zip(requests, result["jobs"]):
        row["boundaries"] = boundaries(root, side, key, row)
    return result


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        require(
            len(args) % 3 == 0 and all(re.fullmatch(overhead.ID, j) for j in args[2::3])
        )
        jobs = [(s, k, int(j)) for s, k, j in zip(args[::3], args[1::3], args[2::3])]
        print(json.dumps(extract(Path.cwd(), jobs), allow_nan=False))
    except Exception:
        sys.exit("Invalid or incomplete job boundary evidence")
