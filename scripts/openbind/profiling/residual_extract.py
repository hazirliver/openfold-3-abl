"""Read a private synthetic residual capture, retaining only checked counters."""

import csv
import json
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import hopper_extract as trace
from scripts.openbind.profiling import norm_extract as counters
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.residual_counters import ARMS, MAX_RUNS, validate


def profile(folder, arm):
    require(arm in ARMS)
    runs = {}
    for tool, limit in MAX_RUNS.items():
        lines = (folder / f"{arm}.{tool}.runs").read_text().splitlines()
        require(1 <= len(lines) <= limit and lines == ["start ok"] * len(lines))
        runs[tool] = len(lines)
    path = folder / f"{arm}.sqlite"
    version, kernels = trace.launches(path, arm, phases=("forward",))
    require(counters.backward_fills(path, arm)["count"] == 0)
    fused = arm.endswith("-fused")
    roles = ["fused"] if fused else ["multiply", "add"]
    require(len(kernels) == len(roles))
    with (folder / f"{arm}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        units = next(reader, None)
        require(units and not units["ID"])
        require(len(reader.fieldnames) == len(set(reader.fieldnames)))
        rows = list(reader)
    require(len(kernels) == len(rows))
    entries = []
    for i, (kernel, row, role) in enumerate(zip(kernels, rows, roles, strict=True)):
        if fused:
            require(kernel[2] == "_residual")
        else:
            require(
                kernel[2]
                in (
                    "vectorized_elementwise_kernel",
                    "elementwise_kernel",
                    "unrolled_elementwise_kernel",
                )
            )
        entry = counters.entry(i, kernel, row, role)
        require(entry["metrics"][counters.HBM] > 0)
        entries.append(entry)
    return dict(
        application_runs=runs,
        nsys_version=version,
        entries=entries,
        hbm_bytes=sum(e["metrics"][counters.HBM] for e in entries),
        l2_bytes=sum(e["metrics"][counters.L2] for e in entries),
    )


def extract(folder):
    require(not folder.is_symlink())
    folder = folder.resolve()
    root = folder.parent
    job = (root / "id").read_text().strip()
    require(re.fullmatch("[1-9][0-9]*", job) and folder.name == "results-" + job)
    require((folder / "verified").is_file() and not (folder / "verified").is_symlink())
    require(
        re.fullmatch(
            r"residual-counters 768 worker-[0-9]+",
            (root / "selection").read_text().strip(),
        )
    )
    digest = checks.manifest(root, "residual-bf16")
    lines = (root / "hopper.sha256").read_text().splitlines()
    for name in (
        "residual_counters.py",
        "residual_counters.sh",
        "residual_extract.py",
        "hopper_checks.py",
        "hopper_extract.py",
        "norm_extract.py",
        "norm_counters.py",
    ):
        relative = "scripts/openbind/profiling/" + name
        require(f"{trace.digest(root / relative)}  {relative}" in lines)
    files = ["requested.txt", "check.log", "ncu.version"]
    for arm in ARMS:
        files.extend(
            f"{arm}.{suffix}"
            for suffix in (
                "nsys.runs",
                "ncu.runs",
                "csv",
                "sqlite",
                "nsys-rep",
                "ncu-rep",
                "nsys.log",
                "ncu.log",
            )
        )
    receipts = {}
    for name in files:
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0)
        receipts[name] = trace.digest(path)
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*([0-9.]+),\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == checks.GPU and float(info[0][2]) == 700)
    require(
        (folder / "requested.txt").read_text().strip() == ",".join(counters.METRICS)
    )
    version = re.search(
        r"\bVersion\s+([0-9]+(?:\.[0-9]+){2,4})\b", (folder / "ncu.version").read_text()
    )
    require(version)
    check = validate(
        json.loads((folder / "check.log").read_text(), object_pairs_hook=checks.unique)
    )
    profiles = {a: profile(folder, a) for a in ARMS}
    require(len({p["nsys_version"] for p in profiles.values()}) == 1)
    return dict(
        job_id=int(job),
        experiment="residual-counters",
        crop=768,
        manifest_sha256=digest,
        receipt_sha256=receipts,
        ncu_version=version[1],
        driver=info[0][1],
        power_limit_w=700,
        check=check,
        profiles=profiles,
    )


if __name__ == "__main__":
    try:
        print(
            json.dumps(
                extract(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")
            )
        )
    except (ValueError, OSError, KeyError, RuntimeError, ArithmeticError):
        sys.exit("Residual capture verification failed")
