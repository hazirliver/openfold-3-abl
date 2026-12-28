"""Export the bounded dense N05 probe from its stage root.

Use python3 -B - results-JOB < scripts/openbind/profiling/norm_extract.py.
Compare manifest_sha256 with the independent dry run before publication.
"""

import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import hopper_extract as trace
from scripts.openbind.profiling.hopper_checks import expect, finite, positive, require
from scripts.openbind.profiling.norm_counters import ARMS, MAX_RUNS

CAPTURE = 8181
CROP, GRAD_NORM, INPUT = checks.NORM_CAPTURES[CAPTURE]
HBM = "dram__bytes.sum"
SAT = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
L2 = "lts__t_bytes.sum"
OCC = "sm__warps_active.avg.pct_of_peak_sustained_active"
METRICS = (HBM, SAT, L2, OCC)
# In the 2.10 build on 9254 the two FP32 upcasts share the generic
# TensorIterator copy symbol. Its demangled name omits the source dtype.
CAST_SYMBOL = "78768edf8c795bdf3f7ffc8226e97b3d5222e055004d8248cef09959eec14dde"
ORDERED_GRAD = "7f2e0adcfc7471e588d3d8a4e6899c3f69a07528f3610709373f3188fd484ec8"
PINNED = dict(
    [
        (
            "norm_counters.py",
            "1195e14547e41f96fb4dcbf6ce82e88588e1f0432bbcb8d68ca3aaad76b879fc",
        ),
        (
            "norm_counters.sh",
            "2078a3d7dcba014f8afca000d8e76c807a145e078d957d2790854c5092f91606",
        ),
        (
            "check_pair_norm.py",
            "962253d41bdba3174b19aacee5c39ee0f28c4f03b9dcf07ecc211fae7ccd20fc",
        ),
        (
            "pair_norm_bf16.py",
            "199808ca39f00dfc8b15c32b65bf154ee0a8d84cd3916ba10460af82d849acd2",
        ),
        (
            "pair_norm_grad.py",
            "0aa026fc66ce4baa4be891dd71b5cbc76b07280bd7b00552d92e048738aceeb5",
        ),
    ]
)


def timings(row):
    """Only the dense event replay contributes timing or paired ratios."""
    fields = ("forward_ms", "backward_ms", "total_ms", "no_grad_ms")
    times = dict.fromkeys(ARMS, dict.fromkeys(fields, positive))
    errors = dict.fromkeys(
        ("output", "input", "weight", "bias"), lambda v: finite(v) and v >= 0
    )
    stride = [CROP * CROP * 128, CROP * 128, 128, 1]
    expect(
        row,
        dict(
            tokens=CROP,
            step=236,
            shape=[1, CROP, CROP, 128],
            stride=stride,
            grad_stride=stride,
            transposed=0,
            amp=0,
            eps=1e-5,
            grad_norm=lambda v: (
                positive(v) and math.isclose(v, GRAD_NORM, rel_tol=1e-6)
            ),
            public_bf16=1,
            no_grad_exact=1,
            input_roundtrip=1,
            grad_roundtrip=1,
            capture_input_grad=0,
            capture_exact=1,
            inputs_unchanged=1,
            rng_unchanged=1,
            repeat_exact=dict.fromkeys(ARMS, 1),
            bitwise=dict.fromkeys(errors, lambda v: type(v) is int and v in (0, 1)),
            relative_l2=errors,
            max_abs=errors,
            within_tolerance=True,
            warmup=4,
            pairs=20,
            samples=[dict(first=i % 2, **times) for i in range(20)],
            medians=times,
            median_paired_speedup=positive,
        ),
    )
    err = row["relative_l2"]
    require(row["bitwise"]["output"] == 1)
    require(err["input"] <= 1e-4 and max(err["weight"], err["bias"]) <= 1e-5)
    for key in errors:
        if row["bitwise"][key]:
            require(err[key] == row["max_abs"][key] == 0)
    samples = row["samples"]
    for arm in ARMS:
        for sample in samples:
            t = sample[arm]
            require(
                math.isclose(
                    t["forward_ms"] + t["backward_ms"],
                    t["total_ms"],
                    abs_tol=1e-5,
                    rel_tol=1e-5,
                )
            )
        require(
            row["medians"][arm]
            == {k: median(s[arm][k] for s in samples) for k in fields}
        )
    require(
        row["median_paired_speedup"]
        == median(s["direct"]["total_ms"] / s["grad"]["total_ms"] for s in samples)
    )
    return row


def roles(kernels, arm):
    """Name the operations by the vetted implementation and launch sequence."""
    names = [k[2] for k in kernels]
    require(len(kernels) == (8 if arm == "direct" else 3))
    require([k[-1] for k in kernels] == ["forward"] + ["backward"] * (len(kernels) - 1))
    require(names[0] == "_forward")
    require(kernels[0][4:10] == (CROP * CROP // 4, 1, 1, 128, 1, 1))
    if arm == "grad":
        require(names[1:] == ["_backward", "_affine"])
        require(kernels[1][4:10] == (2048, 1, 1, 128, 1, 1))
        require(kernels[2][4:10] == (32, 1, 1, 256, 1, 1))
        return ["forward", "dx_and_partials", "affine_reduce"]

    # Native backward expands dy then x. These calls can share a symbol.
    require(kernels[1][1:10] == kernels[2][1:10])
    for i in (1, 2, 7):
        require(re.fullmatch(r"(?:unrolled_|vectorized_)?elementwise_kernel", names[i]))
        require("copy_kernel_cuda" in kernels[i][1])
    source = kernels[1][1]
    generic_cast = (
        names[1] == "unrolled_elementwise_kernel"
        and kernels[1][4:10] == (147456, 1, 1, 128, 1, 1)
        and "direct_copy_kernel_cuda" in source
        and "LoadWithCast" in source
        and "StoreWithCast" in source
        and hashlib.sha256(kernels[1][3].encode()).hexdigest() == CAST_SYMBOL
    )
    require("BFloat16" in source or generic_cast)
    require("bfloat16_copy_kernel_cuda" in kernels[7][1])
    require(
        names[3]
        in ("layer_norm_grad_input_kernel_vectorized", "layer_norm_grad_input_kernel")
    )
    require(
        names[4:7]
        == ["GammaBetaBackwardCUDAKernelTemplate", "reduce_kernel", "reduce_kernel"]
    )
    return [
        "forward",
        "dy_to_fp32",
        "x_to_fp32",
        "dx_fp32",
        "affine_partials",
        "affine_reduce_1",
        "affine_reduce_2",
        "dx_to_bf16",
    ]


def entry(i, kernel, row, role):
    geometry = trace.dimensions(row["Grid Size"]) + trace.dimensions(row["Block Size"])
    require(str(i) == row["ID"] and geometry == kernel[4:10])
    require(re.search(rf"(?<!\w){re.escape(kernel[2])}(?!\w)", row["Kernel Name"]))
    metrics = {key: trace.metric(row, key) for key in METRICS}
    require(0 < metrics[OCC] <= 100 and metrics[SAT] <= 100)
    require(metrics[L2] > 0)
    return dict(
        ordinal=i,
        phase=kernel[-1],
        role=role,
        name=kernel[2],
        symbol_sha256=hashlib.sha256(kernel[3].encode()).hexdigest(),
        geometry=geometry,
        nsys_us=kernel[-2] / 1000,
        metrics=metrics,
    )


def backward_fills(path, arm):
    """Track native reductions' small semaphore clears outside NCU byte totals."""
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            require(
                not db.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_MEMCPY").fetchone()
            )
        fills = []
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            total = db.execute(
                "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMSET"
            ).fetchone()[0]
            require(total <= (2 if arm == "direct" else 0))
            fills = db.execute("""
                SELECT m.rowid,m.bytes,m.value,m.end-m.start
                FROM CUPTI_ACTIVITY_KIND_MEMSET m
                JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=m.correlationId
                    AND (r.globalTid & -16777216)=m.globalPid
                JOIN NVTX_EVENTS n ON n.start<=r.start AND n.end>r.start
                    AND n.text='backward'
            """).fetchall()
            require(total == len(fills) == len({r[0] for r in fills}))
            require(
                all(size == 4 and value == 0 and t > 0 for _, size, value, t in fills)
            )
    return dict(
        count=len(fills),
        logical_bytes=sum(r[1] for r in fills),
        summed_nsys_us=sum(r[3] for r in fills) / 1000,
    )


def profile(folder, arm):
    runs = {}
    for tool, limit in MAX_RUNS.items():
        lines = (folder / f"{arm}.{tool}.runs").read_text().splitlines()
        require(1 <= len(lines) <= limit and lines == ["start ok"] * len(lines))
        runs[tool] = len(lines)
    path = folder / f"{arm}.sqlite"
    version, kernels = trace.launches(path, arm)
    labels = roles(kernels, arm)
    fills = backward_fills(path, arm)
    with (folder / f"{arm}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        units = next(reader, None)
        require(units and not units["ID"])
        require(len(reader.fieldnames) == len(set(reader.fieldnames)))
        rows = list(reader)
    require(len(rows) == len(kernels))
    entries = [entry(i, kernel, rows[i], labels[i]) for i, kernel in enumerate(kernels)]
    phases = {}
    for phase in trace.PHASES:
        launches = [e for e in entries if e["phase"] == phase]
        phases[phase] = dict(
            launches=len(launches),
            hbm_bytes=sum(e["metrics"][HBM] for e in launches),
            l2_bytes=sum(e["metrics"][L2] for e in launches),
            summed_nsys_us=sum(e["nsys_us"] for e in launches),
        )
        require(phases[phase]["hbm_bytes"] > 0)
    return dict(
        application_runs=runs,
        nsys_version=version,
        phases=phases,
        backward_zero_fills=fills,
        entries=entries,
    )


def provenance(root):
    # Validate the full base snapshot and require every extra profiling source.
    digest = checks.manifest(root, "pair-bf16")
    sources = {}
    lines = (root / "hopper.sha256").read_text().splitlines()
    for name in (
        *PINNED,
        "hopper.sbatch",
        "norm_extract.py",
        "hopper_extract.py",
        "hopper_checks.py",
    ):
        relative = "scripts/openbind/profiling/" + name
        sources[name] = trace.digest(root / relative)
        require(f"{sources[name]}  {relative}" in lines)
        if name == "pair_norm_grad.py" and sources[name] == ORDERED_GRAD:
            continue
        if name in PINNED:
            require(PINNED[name] == sources[name])
    return digest, sources


def extract(folder):
    require(not folder.is_symlink())
    folder = folder.resolve()
    root = folder.parent
    job = (root / "id").read_text().strip()
    require(re.fullmatch(r"[1-9][0-9]*", job) and folder.name == "results-" + job)
    require((folder / "verified").is_file() and not (folder / "verified").is_symlink())
    require(
        re.fullmatch(
            r"norm-counters 8181 worker-[0-9]+",
            (root / "selection").read_text().strip(),
        )
    )
    manifest, sources = provenance(root)
    files = ["input.sha256", "requested.txt", "check.log", "ncu.version"]
    files += [
        f"{arm}.{suffix}"
        for arm in ARMS
        for suffix in (
            "nsys.runs",
            "ncu.runs",
            "csv",
            "sqlite",
            "ncu-rep",
            "nsys-rep",
            "nsys.log",
            "ncu.log",
        )
    ]
    receipts = {}
    for name in files:
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0)
        receipts[name] = trace.digest(path)
    require((folder / "input.sha256").read_text().strip() == INPUT)
    require((folder / "requested.txt").read_text().strip() == ",".join(METRICS))
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*([0-9.]+),\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == checks.GPU and positive(float(info[0][2])))
    version = re.search(
        r"\bVersion\s+([0-9]+(?:\.[0-9]+){2,4})\b", (folder / "ncu.version").read_text()
    )
    require(version)
    records = [
        json.loads(line, object_pairs_hook=checks.unique)
        for line in (folder / "check.log").read_text().splitlines()
        if line.lstrip().startswith("{")
    ]
    require(len(records) == 1)
    clean = timings(records[0])
    profiles = {arm: profile(folder, arm) for arm in ARMS}
    require(profiles["direct"]["nsys_version"] == profiles["grad"]["nsys_version"])
    a, b = (profiles[arm]["entries"][0] for arm in ARMS)
    require(a["symbol_sha256"] == b["symbol_sha256"])
    return dict(
        experiment="norm-counters",
        job_id=int(job),
        capture_job=CAPTURE,
        crop=CROP,
        input_sha256=INPUT,
        manifest_sha256=manifest,
        acquisition=dict(
            gpu=checks.GPU,
            torch=checks.TORCH,
            driver=info[0][1],
            power_limit_w=float(info[0][2]),
            ncu_version=version[1],
            replay_mode="application",
            cache_control="none",
            clock_control="none",
            metrics=METRICS,
            source_sha256=sources,
        ),
        timings=clean,
        profiles=profiles,
        sha256=receipts,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the results-JOB directory")
    try:
        print(
            json.dumps(
                extract(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")
            )
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        csv.Error,
        sqlite3.Error,
    ):
        sys.exit("Norm counter verification failed")
