"""Test whether input height predicts *relative* sync arrival on held-out steps.

Emit a stdlib reader per existing verified campaign with --emit. Use the staged
candidate environment in that campaign. The reader drops absolute clocks and
hardware identifiers. Run without --emit locally on the three exported JSON
objects in job order. Use only same-host differences, even on two nodes.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import phase_followup as prior
from scripts.openbind.profiling.hopper_checks import unique

JOBS = {9333: "", 9334: "-2x4", 9349: "-receiver"}
STEPS = range(221, 245)
# Each entry counts the previous reduction exit through the next entry.
# Exclude waiting for input separately. The previous optimizer step is included.
COLUMNS = (
    "backward",
    "unassigned",
    "_train_diffusion",
    "loss",
    "pairformer_stack",
    "sample_diffusion",
    "clip_and_accumulate",
    "wait",
)
MODES = ("arrival", "excluding_wait", *COLUMNS, "remainder")

CALL = """
import sys
try:
    root = Path.cwd()
    job = int(sys.argv[1])
    proof = extract(root, job)
    per = proof["per_node"]
    view = skew(root, proof, segments)
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    times, heights, windows = [], [], []
    for rank in range(8):
        folder = root / "observations/candidate-phases"
        record = json.loads((folder / f"phase-{rank:05d}.json").read_bytes())
        times.append(intervals(record, segments))
        chunks = json.loads((run / f"chunk-{rank:05d}.json").read_bytes())
        heights.append({row["step"]:row["height"] for row in chunks})
    for step in range(221,245):
        for node in range(proof["nodes"]):
            ranks = range(node*per,(node+1)*per)
            start = min(times[r][step][0] for r in ranks)
            data = []
            for r in ranks:
                prev, end, cost = times[r][step]
                selected = [cost.get(k,0) for k in COLUMNS]
                data.append([heights[r][step],end-start,*selected,end-start-sum(selected)])
            windows.append([step,node,data])
    print(json.dumps(dict(proof=proof, arrivals=view, windows=windows),allow_nan=False))
except Exception as error:
    tb = error.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Failure in %s at %d" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""


def emit():
    energy, marker, _ = (
        (prior.HERE / "phase_energy.py")
        .read_text()
        .partition('if __name__ == "__main__":')
    )
    prior.require(marker)
    return "\n".join(
        [
            energy,
            (prior.HERE / "phase_skew.py").read_text(),
            f"COLUMNS={COLUMNS!r}",
            CALL,
        ]
    )


def check_data(job, report, folder=prior.ROOT):
    suffix = JOBS[job]

    def archived(name):
        path = folder / f"stack-compile-768-{name}{suffix}.json"
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    proof = archived("phases")
    arrivals = archived("followup")["arrivals"]
    prior.require(
        set(report) == {"proof", "arrivals", "windows"}
        and report["proof"] == proof
        and report["arrivals"] == arrivals
        and job == proof["job"] == arrivals["job"]
        and proof["reference_job"] == 9310
        and proof["verified_draws"] == 352
    )
    windows = report["windows"]
    indices = [(s, n) for s in STEPS for n in range(proof["nodes"])]
    prior.require([(s, n) for s, n, _ in windows] == indices)
    for step, node, rows in windows:
        prior.require(
            type(step) is type(node) is int and len(rows) == proof["per_node"]
        )
        for row in rows:
            prior.require(
                len(row) == len(COLUMNS) + 3
                and all(type(v) is int and v >= 0 for v in row)
                and 342 <= row[0] <= 14388
                and 0 < row[1] == sum(row[2:])
            )
    # Reconstruct the published per-window spread and all critical-path means.
    sync = {
        (w["step"], w["node"]): w["stream"]["arrival_spread_ms"]
        for w in proof["sync_windows"]
    }
    for step, node, rows in windows:
        times = [r[1] for r in rows]
        prior.require(math.isclose((max(times) - min(times)) / 1e6, sync[step, node]))
    for mode in ("arrival", *COLUMNS):
        values = [measure(rows, mode) for _, _, rows in windows]
        late = [
            max(range(len(rows)), key=lambda i: rows[i][1]) for _, _, rows in windows
        ]
        delta = fmean(v[i] - fmean(v) for v, i in zip(values, late, strict=True))
        ref = arrivals if mode == "arrival" else arrivals["phases"][mode]
        prior.require(math.isclose(delta, ref["latest_minus_mean_ms"], abs_tol=1e-8))
    return windows


def measure(rows, mode):
    if mode == "excluding_wait":
        return [(r[1] - r[2 + COLUMNS.index("wait")]) / 1e6 for r in rows]
    index = MODES.index(mode)
    return [r[index or 1] / 1e6 for r in rows]


def center(values):
    avg = fmean(values)
    return [x - avg for x in values]


def vectors(windows, mode, power):
    for _, _, rows in windows:
        x = center([(r[0] / 1000) ** power for r in rows])
        yield x, center(measure(rows, mode))


def fit(windows, mode, power):
    data = list(vectors(windows, mode, power))
    norm = sum(t * t for x, _ in data for t in x)
    prior.require(norm > 0)
    return sum(a * b for x, y in data for a, b in zip(x, y, strict=True)) / norm


def score(windows, mode, power, slope):
    total = residual = 0
    count = 0
    estimates, observed, errors = [], [], []
    for x, y in vectors(windows, mode, power):
        pred = [a * slope for a in x]
        count += len(y)
        total += sum(z * z for z in y)
        residual += sum((a - b) ** 2 for a, b in zip(y, pred, strict=True))
        estimates.append(max(pred))
        observed.append(max(y))
        errors.append(abs(max(pred) - max(y)))
    return dict(
        relative_mse_reduction=1 - residual / total if total else None,
        baseline_rmse_ms=math.sqrt(total / count),
        predicted_rmse_ms=math.sqrt(residual / count),
        predicted_max_ms=fmean(estimates),
        actual_max_ms=fmean(observed),
        median_max_error_ms=median(errors),
    )


def analyze(all_windows):
    # Train only on the earlier synchronous 1x8 prefix. All evaluation draws
    # are later in the same schedule. The three tests share those same draws.
    base = all_windows[9333]
    for windows in all_windows.values():
        for step in STEPS:
            sizes = [r[0] for s, _, rows in windows if s == step for r in rows]
            prior.require(sizes == [r[0] for r in base[step - 221][2]])
    train = [w for w in base if w[0] <= 232]
    tests = {j: [w for w in rows if w[0] > 232] for j, rows in all_windows.items()}
    models = {}
    for power in [1, 2]:
        cols = models[str(power)] = {}
        for mode in MODES:
            slope = fit(train, mode, power)
            cols[mode] = dict(
                slope=slope,
                test={
                    str(j): score(group, mode, power, slope)
                    for j, group in tests.items()
                },
            )
    return dict(
        fit_job=9333,
        fit_steps=[221, 232],
        test_steps=[233, 244],
        test_windows={str(k): len(v) for k, v in tests.items()},
        models=models,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.emit:
        if args.out:
            parser.error("Choose either a reader or an output path")
        print(emit())
        return
    stream = [json.loads(line, object_pairs_hook=unique) for line in sys.stdin]
    windows = {j: check_data(j, r) for j, r in zip(JOBS, stream, strict=True)}
    result = json.dumps(analyze(windows), indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
