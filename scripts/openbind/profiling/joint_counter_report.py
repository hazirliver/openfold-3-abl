"""Read the 8138 replay in the private probe folder with python3 -BS - JOB.

Use --validate JOB locally on its JSON output. Timing comes from the separate
ordinary event run. Hardware counters use kernel replay, cache flush on
every pass and unmodified clocks. Percentages are launch means.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

MANIFEST = "b182eab62fcbf7751dc91d31f7fd7216afea92c957e0970d7e2b854b4e8c8d35"
KEYS = (
    "registers",
    "shared_bytes",
    "dram_bytes",
    "dram_pct",
    "l2_bytes",
    "occupancy_pct",
    "tensor_pct",
    "eligible_warps",
    "issue_pct",
    "barrier_pct",
    "long_scoreboard_pct",
    "short_scoreboard_pct",
    "instructions",
    "local_loads",
    "local_stores",
    "load_conflicts",
    "store_conflicts",
    "load_wavefronts",
    "store_wavefronts",
)
STAGES = [
    "pack_qkv_kernel",
    "triangle_forward_tma_kernel",
    "triangle_delta_shadow_kernel",
    *(["sr_leaf_kernel", "dq_dbias_finalize_kernel"] * 4),
    "sr_dq_reduce_kernel",
]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    require(path.resolve(strict=True) == path and path.is_file(), "Linked receipt")
    return path.read_bytes()


def geometry(row):
    def dim(field):
        match = re.fullmatch(r"\((\d+), (\d+), (\d+)\)", row[field + " Size"])
        require(match, "Invalid launch geometry")
        return list(map(int, match.groups()))

    return dim("Grid") + dim("Block")


def extract(root, job):
    manifest = read(root / "hopper.sha256")
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Different probe")
    for line in manifest.decode().splitlines():
        stamp, name = line.split("  ", 1)
        require(
            hashlib.sha256(read(root / name)).hexdigest() == stamp, "Snapshot drift"
        )
    folder = root / f"results-{job}"
    require(
        int(read(root / "id")) == job and read(folder / "verified") == b"",
        "Missing completion",
    )
    config = read(root / "selection").decode().split()
    require(config[:2] == ["tpf-joint", "8138"], "Different experiment")
    sources = read(root / "scripts/openbind/profiling/joint_counters.sh").decode()
    names = read(folder / "requested.txt").decode().strip().split(",")
    require(
        names == sources.split("metrics=(\n")[1].split("\n)")[0].split(), "Metric order"
    )
    rows = csv.DictReader(read(folder / "joint.csv").decode().splitlines(), strict=True)
    units = next(rows)
    require(not units["ID"] and len(units) == len(rows.fieldnames), "Column drift")
    logs = read(folder / "joint.ncu.log").decode()
    passes = [int(n) for n in re.findall(r" - (\d+) pass(?:es)?\b", logs)]
    data = []
    for i, (row, n) in enumerate(zip(rows, passes, strict=True)):
        require(row["ID"] == str(i) and n > 0, "Missing kernel")
        name = re.search(r"\bturbopairformer_(\w+)", row["Kernel Name"])[1]
        metrics = {}
        for k, col in zip(KEYS, names, strict=True):
            raw = row[col].replace(",", "")
            if raw in ("", "n/a") and k == "shared_bytes":
                continue
            v = float(raw)
            require(
                math.isfinite(v) and v >= 0 and (not k.endswith("_pct") or v <= 100),
                "Bad counter",
            )
            metrics[k] = int(v) if v.is_integer() else v
        data.append(
            dict(kernel=name, passes=n, geometry=geometry(row), metrics=metrics)
        )

    def proof(text):
        (row,) = [
            json.loads(line)
            for line in text.splitlines()
            if line.startswith('{"input_sha256"')
        ]
        return row

    return dict(
        job=job,
        manifest=MANIFEST,
        version=read(folder / "ncu.version").decode().splitlines()[-1],
        timing=proof(read(folder / "check.log").decode()),
        profile=proof(logs),
        rows=data,
    )


def summarize(rows):
    require(len(rows) == 24, "Expected the full pair of calls")
    result = {}
    for offset, arm in ((0, "wheel"), (12, "joint")):
        stages = {}
        for i, name in enumerate(STAGES):
            row = rows[i + offset]
            leaf = name == "sr_leaf_kernel"
            expected = name + "_stats" if offset and leaf else name
            require(
                row["kernel"] == expected and row["passes"] > 0, "Different dispatch"
            )
            if offset:
                require(row["geometry"] == rows[i]["geometry"], "Launch shape drift")
            if leaf:
                require(
                    row["geometry"] == [12, 4, 24 if i == 9 else 56, 256, 1, 1],
                    "Unexpected leaf",
                )
            if i == 1:
                require(
                    row["geometry"] == [12, 4, 768, 128, 1, 1], "Unexpected forward"
                )
            stages.setdefault(name, []).append(row["metrics"])
        result[arm] = {}
        for name, items in stages.items():
            stats = {}
            for key in KEYS:
                if key == "shared_bytes" and all(key not in row for row in items):
                    continue
                values = [row[key] for row in items]
                if key in ("shared_bytes", "registers"):
                    require(len(set(values)) == 1, "Variable kernel resources")
                    stats[key] = values[0]
                elif key.endswith("_pct") or key == "eligible_warps":
                    stats[key] = fmean(values)
                else:
                    stats[key] = sum(values)
            result[arm][name] = stats
    return result


def validate(data, job):
    from scripts.openbind.profiling import tpf_joint

    require(data["job"] == job and data["manifest"] == MANIFEST, "Wrong job")
    for k in ("timing", "profile"):
        tpf_joint.validate(data[k])
    require(
        data["timing"]["machine"] == data["profile"]["machine"], "Different binaries"
    )
    row = data["timing"]
    return dict(
        job=job,
        manifest=MANIFEST,
        version=data["version"],
        method="kernel",
        clock="none",
        cache="all",
        passes=[x["passes"] for x in data["rows"]],
        median_ms=row["median_ms"],
        paired=row["paired"],
        metrics=summarize(data["rows"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=int)
    cli.add_argument("--validate", action="store_true")
    args = cli.parse_args()
    data = (
        validate(json.load(sys.stdin), args.job)
        if args.validate
        else extract(Path.cwd(), args.job)
    )
    print(json.dumps(data, allow_nan=False, indent=2))
