"""Extract portable per-node diagnostics from separate rank-local Nsight replays."""

import json
import os
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import gpu_extract, nsys_extract
from scripts.openbind.summarize import provenance, require


def extract(path, rank):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        report, detail = nsys_extract.extract(db, rank, 233, 237)
    require(not report["warnings"], str(report["warnings"]))
    work = Counter()
    count = Counter()
    for row in detail["launches"]:
        key = row["id"]
        work[key] += row["work_ms"]
        count[key] += row["count"]
    require(bool(work), "No attributed kernels")
    report["kernels"] = {
        k: dict(name=detail["symbols"][k]["short"], ms=work[k], calls=count[k])
        for k in work
    }
    return report


def main(run, reference):
    base = Path(os.environ["ATTEMPT"])
    directory = Path(os.environ["PAIR_ROOT"]) / "observations"
    summary = json.loads((reference / "summary.json").read_text())
    world = summary["world_size"]
    ids = []
    for r in range(world):
        with (run / "metrics" / f"rank-{r:05d}.jsonl.partial").open() as f:
            start = json.loads(f.readline())
        ids.append(start["device_assignment"])
    prov = provenance(run, start, ids)
    require(
        prov == summary["provenance"] and prov["dispatch_observed"],
        "Replay identity mismatch",
    )
    prefix = json.loads((base / "prefix.json").read_text())
    values = []
    for r in range(0, world, int(os.environ["OF3_PER_NODE"])):
        raw = base / f"rank-{r}"
        require((raw / "window.nsys-rep").stat().st_size > 0, "Missing trace")
        values.append(extract(raw / "window.sqlite", r))
        views = directory.parent / "views"
        views.mkdir(exist_ok=True)
        key = os.environ["RUN_KEY"]
        gpu_extract.nsys(raw / "window.sqlite", views / f"{key}-{r}.json", r)
    result = dict(
        job=os.environ["SLURM_JOB_ID"],
        reference=reference.name,
        provenance=prov,
        prefix=prefix,
        traces=values,
    )
    with (directory / (os.environ["RUN_KEY"] + ".json")).open("x") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
