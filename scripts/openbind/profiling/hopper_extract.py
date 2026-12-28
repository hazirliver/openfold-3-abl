"""Verify private hopper.sbatch attention results and emit sanitized measurements.

Run with one results-JOB directory as argument. Supports python3 - "$results".
The recorded protocol alternates providers. Its per-arm event arrays preserve
pair order but do not independently timestamp the launch order.
"""

import csv
import hashlib
import json
import math
import re
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path

ARMS = ("cueq", "turbo")
PHASES = ("forward", "backward")
# The log lacks interleaved timestamps. Bind the protocol and derived tensor
# shape to the replay implementation that actually validates these fields.
REPLAY_SHA256 = "387886934502b7164238fca37a08efb13fdc9e664fa37dce06bbe286505eee1b"
METRICS = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "lts__t_bytes.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_local_st.sum",
    "launch__registers_per_thread",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def logs(text):
    records = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    require(records, "Missing acquisition record")
    case = records[0]
    require(
        set(case) == {"step", "crop", "relative_l2"}
        and type(case["step"]) is int
        and case["step"] == 236
        and type(case["crop"]) is int
        and case["crop"] in (384, 640, 768),
        "Wrong input shape or update",
    )
    errors = case["relative_l2"]
    require(
        set(errors) == {"output", "dq", "dk", "dv", "dbias"}
        and all(finite(v) and 0 <= v <= 0.05 for v in errors.values()),
        "Missing or invalid numerical check",
    )
    return case, records[1:]


def events(records):
    require([r["arm"] for r in records] == list(ARMS), "Incomplete timed arms")
    timings = {}
    for record in records:
        samples = record["samples_ms"]
        require(len(samples) == 20, "Expected 20 event samples per arm")
        for row in samples:
            require(
                len(row) == 3
                and all(finite(v) and v > 0 for v in row)
                and math.isclose(row[0] + row[1], row[2], abs_tol=0.002),
                "Invalid forward, backward or total time",
            )
        medians = [statistics.median(col) for col in zip(*samples)]
        require(
            len(record["median_ms"]) == 3
            and all(finite(v) for v in record["median_ms"])
            and medians == record["median_ms"],
            "Incorrect timing medians",
        )
        timings[record["arm"]] = dict(median_ms=medians, samples_ms=samples)
    return timings


def launches(path, arm, *, phases=PHASES):
    # Match NVTX phases by host submission, including autograd worker threads.
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        args = {
            v
            for (v,) in db.execute(
                "SELECT value FROM META_DATA_CAPTURE "
                "WHERE name LIKE 'PROCESS_0:ARGUMENT_%'"
            )
        }
        require("--profile" in args and arm in args, "Wrong nsys acquisition arm")
        version = db.execute(
            "SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_PRODUCT_VERSION'"
        ).fetchone()
        require(
            version and re.fullmatch(r"[0-9.]+", version[0]), "Missing nsys version"
        )
        total, devices, processes = db.execute(
            "SELECT count(*), count(DISTINCT deviceId), count(DISTINCT globalPid) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        rows = db.execute("""
            SELECT k.rowid, d.value, s.value, m.value, k.gridX, k.gridY, k.gridZ,
                   k.blockX, k.blockY, k.blockZ, k.end-k.start, n.text
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds d ON d.id=k.demangledName
            JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds m ON m.id=k.mangledName
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
              ON r.correlationId=k.correlationId
             AND (r.globalTid & -16777216)=k.globalPid
            JOIN NVTX_EVENTS n ON n.start<=r.start AND n.end>r.start
              AND n.text IN ('forward','backward')
            ORDER BY r.start, k.start, k.rowid
        """).fetchall()
    require(
        devices == processes == 1
        and total == len(rows) == len({row[0] for row in rows})
        and {r[-1] for r in rows} == set(phases)
        and all(
            PHASES.index(a[-1]) <= PHASES.index(b[-1]) for a, b in zip(rows, rows[1:])
        )
        and all(r[-2] > 0 for r in rows),
        "Incomplete nsys launch mapping",
    )
    return version[0], rows


def dimensions(value):
    match = re.fullmatch(r"\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*", value)
    require(match, "Invalid NCU dimensions")
    dims = tuple(map(int, match.groups()))
    require(min(dims) > 0, "Empty launch")
    return dims


def metric(row, key):
    value = row.get(key)
    require(value and value.lower() != "n/a", "Missing NCU metric " + key)
    try:
        number = float(value.replace(",", ""))
    except ValueError:
        raise ValueError("Malformed NCU metric " + key) from None
    require(math.isfinite(number) and number >= 0, "Invalid NCU metric " + key)
    return number


def entry(i, kernel, row, passes):
    _, demangled, name, mangled, *rest = kernel
    geometry = dimensions(row["Grid Size"]) + dimensions(row["Block Size"])
    require(
        row["ID"] == str(i) and tuple(rest[:6]) == geometry,
        f"NCU ordinal or geometry mismatch at {i}",
    )
    require(
        re.search(rf"(?<!\w){re.escape(name)}(?!\w)", row["Kernel Name"]),
        f"NCU symbol mismatch at {i}",
    )
    metrics = {k: metric(row, k) for k in METRICS}
    require(0 < metrics[METRICS[-1]] <= 255, "Invalid register count")
    safe_name = re.fullmatch(
        r"(?:turbopairformer_[a-z0-9_]+_kernel|cudnn_sm\d+_[a-zA-Z0-9_]+|"
        r"(?:unrolled_|vectorized_)?elementwise_kernel|convert_dq|compute_dot_do_o)",
        name,
    )
    return dict(
        ordinal=i,
        name=name if safe_name else "other",
        id=hashlib.sha256(demangled.encode()).hexdigest()[:16],
        symbol_sha256=hashlib.sha256(mangled.encode()).hexdigest(),
        geometry=geometry,
        phase=rest[-1],
        us=rest[-2] / 1000,
        passes=passes,
        metrics=metrics,
    )


def profile(folder, arm, case):
    for tool in ("nsys", "ncu"):
        text = (folder / f"{arm}.{tool}.log").read_text()
        record, more = logs(text)
        require(not more and record["crop"] == case["crop"], "Wrong profiled input")
    passes = [int(v) for v in re.findall(r" - (\d+) pass(?:es)?\b", text)]
    version, kernels = launches(folder / (arm + ".sqlite"), arm)
    with (folder / (arm + ".csv")).open(newline="") as stream:
        reader = csv.DictReader(stream)
        units = next(reader)
        require(not units["ID"], "Missing NCU unit row")
        rows = list(reader)
    require(
        len(rows) == len(kernels) == len(passes) and min(passes) > 0,
        f"{arm} launch count mismatch "
        f"(NCU {len(rows)}, nsys {len(kernels)}, passes {len(passes)})",
    )
    entries = [entry(i, k, rows[i], passes[i]) for i, k in enumerate(kernels)]
    summed = {
        phase: sum(e["us"] for e in entries if e["phase"] == phase) for phase in PHASES
    }
    return dict(entries=entries, nsys_version=version, summed_us=summed)


def acquisition(folder):
    root = folder.parent
    require((folder / "verified").is_file(), "Missing completion marker")
    job = (root / "id").read_text().strip()
    selection = (root / "selection").read_text().split()
    require(
        re.fullmatch("[1-9][0-9]*", job)
        and folder.name == "results-" + job
        and len(selection) == 3
        and selection[0] == "attention"
        and re.fullmatch("[1-9][0-9]*", selection[1])
        and re.fullmatch("worker-[0-9]+", selection[2]),
        "Mismatched job or capture selection",
    )
    sha = (folder / "input.sha256").read_text().strip()
    require(re.fullmatch("[0-9a-f]{64}", sha), "Invalid input receipt")
    manifest = root / "hopper.sha256"
    lines = manifest.read_text().splitlines()
    sources = {}
    for name in ("hopper_attention.py", "hopper.sbatch"):
        relative = "scripts/openbind/profiling/" + name
        sources[name] = digest(root / relative)
        require(f"{sources[name]}  {relative}" in lines, "Acquisition source mismatch")
    require(
        sources["hopper_attention.py"] == REPLAY_SHA256,
        "Unrecognized timing protocol. Verify the staged replay implementation.",
    )
    require(
        tuple((folder / "requested.txt").read_text().strip().split(",")) == METRICS,
        "Wrong NCU metric list",
    )
    info = re.findall(
        r"(?m)^NVIDIA H100 [^,\n]*,\s*([\d.]+),\s*([\d.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and float(info[0][1]) > 0, "Expected one H100 GPU")
    return dict(
        job_id=int(job),
        capture_job=int(selection[1]),
        input_sha256=sha,
        acquisition=dict(
            gpu="H100",
            driver=info[0][0],
            power_limit_w=float(info[0][1]),
            source_sha256=sources,
            manifest_sha256=digest(manifest),
            event_columns_ms=["forward", "backward", "total"],
            protocol="4 warmup pairs then 20 alternating pairs, cuEq first",
            order_evidence="per-arm samples only, order specified by replay source",
        ),
    )


def extract(folder):
    folder = folder.resolve()
    metadata = acquisition(folder)
    case, rows = logs((folder / "check.log").read_text())
    n = case["crop"]
    timings = events(rows)
    profiles = {arm: profile(folder, arm, case) for arm in ARMS}
    receipts = {}
    for name in ["check.log", "requested.txt"] + [
        arm + "." + ext
        for arm in ARMS
        for ext in (
            "csv",
            "sqlite",
            "ncu-rep",
            "nsys-rep",
            "sass",
            "ncu.log",
            "nsys.log",
        )
    ]:
        path = folder / name
        require(path.stat().st_size, f"Empty evidence file {name}")
        receipts[name] = digest(path)
    return dict(
        **metadata,
        **case,
        shape=[1, n, n, 4, 32],
        timings=timings,
        profiles=profiles,
        sha256=receipts,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the results-JOB directory")
    try:
        print(json.dumps(extract(Path(sys.argv[1])), allow_nan=False))
    except OSError as exc:
        sys.exit(f"Evidence file error ({exc.errno})")
