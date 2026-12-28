"""Match anonymous H100 windows to compiled heights for fixed 768-token draws.

Use --emit in the checkout. Pass the generated code on stdin to the private
stage with the 9625/9626 campaign's candidate/src on PYTHONPATH. Pass only
the resulting shape and sensor matrices into --validate locally.
"""

import hashlib
import inspect
import json
import re
import sys
from statistics import correlation, fmean, pstdev

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_power_adds as adds
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_power_adds import cells

OLD = "stack-power-768-adds.json"
FILE = "stack-power-768-height.json"
TRIAL = (9625, 9626)
PRIOR = [9390, 9518, 9519, 9588, 9589]
PIN = "afd5f787677b344b885dd4d3973c618a95912f32f4f4b6e2b9b3d90473a80576"


def extract(root):
    from scripts.openbind.profiling import compile_chunk
    from scripts.openbind.profiling.graph_depth import read

    # Anchor board order to job 9358, as in the original six-run power study.
    rows = [
        (9358, "hPOFAmYe", "receive"),
        (9390, "ryuFWOkn", "receive"),
        (9518, "YYSOKNYM", "adds-original"),
        (9519, "YYSOKNYM", "adds-fused"),
        (9588, "AoONs8T5", "adds-original"),
        (9589, "AoONs8T5", "adds-fused"),
        (9625, "Lga1wyV4", "adds-original"),
        (9626, "Lga1wyV4", "adds-fused"),
    ]
    previous, current = [], []
    for job, campaign, role in rows:
        base = root / "profiling" / ("repeat-" + campaign)
        monitors = base / "observations" / ("candidate-" + role)
        run = base / "candidate/runs" / f"compare-turbo-768-{job}"
        devices, heights, windows = [], [], []
        for rank in range(8):
            sensor = monitors / f"gpu-{rank:05d}.json"
            chunk = run / f"chunk-{rank:05d}.json"
            require(sensor.resolve() == sensor and chunk.resolve() == chunk)
            record = read(sensor)
            require(record["job"] == str(job) and record["rank"] == rank)
            devices.append(record["device"])
            heights.append(compile_chunk.validate(read(chunk), rank, smoke=False))
            windows.append(cells(record))
        if job == 9358:
            require(
                len(set(devices)) == 8
                and all(re.fullmatch("[a-f0-9]{64}", d) for d in devices)
            )
            order, reference = devices, heights
            continue
        require(devices == order and heights == reference)
        (previous if job < 9625 else current).append(dict(job=job, windows=windows))
    return dict(heights=reference, previous=previous, current=current)


def emit():
    # Reuse exactly the original clock interpolation and sample assignments.
    print("from bisect import bisect_left")
    print("from pathlib import Path")
    print("import json, re, sys")
    print("from scripts.openbind.profiling import observations")
    print("from scripts.openbind.summarize import require as check")
    print("def require(ok, reason='Invalid power evidence'): check(ok, reason)")
    print(inspect.getsource(adds.cells))
    print(inspect.getsource(extract))
    print("try: print(json.dumps(extract(Path.cwd()), allow_nan=False))")
    print("except Exception as exc:")
    print("    tb = exc.__traceback__")
    print("    while tb.tb_next: tb = tb.tb_next")
    print(
        "    sys.exit('Power verification failed in %s at %d' % "
        "(tb.tb_frame.f_code.co_name, tb.tb_lineno))"
    )


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def validated(data, root=card.ROOT, *, private=False):
    earlier = adds.validate(card.read(root / OLD), root)
    prior = [
        dict(job=r["job"], windows=r["board_updates"])
        for r in earlier["runs"]
        if r["group"] == 1
    ]
    require([r["job"] for r in prior] == PRIOR)
    if private:
        require(set(data) == {"heights", "previous", "current"})
        require(digest(data["previous"]) == digest(prior))
        data = dict(
            heights=data["heights"], prior_sha256=digest(prior), current=data["current"]
        )
    require(set(data) == {"heights", "prior_sha256", "current"})
    require(data["prior_sha256"] == digest(prior) and digest(data) == PIN)
    heights = data["heights"]
    require(type(heights) is list and len(heights) == 8)
    require(
        all(
            type(r) is list
            and len(r) == 200
            and all(type(n) is int and 0 < n <= 100000 for n in r)
            for r in heights
        )
    )
    spec = card.softmax_pair(root)
    require(spec.jobs == TRIAL and spec.loop)
    receipt = card.read(root / (spec.timing + ".json"))
    require(type(data["current"]) is list)
    for row, role, job in zip(data["current"], spec.roles, TRIAL, strict=True):
        require(
            set(row) == {"job", "windows"}
            and type(row["job"]) is int
            and row["job"] == job
        )
        case = adds.power.Run(job, "", 1, "", role, "stack-adds-pair")
        adds._summarize(case, row["windows"], receipt[role])
    return data, prior + data["current"]


def centered(matrix):
    """Residuals after removing board and update means, one weight per cell."""
    boards = list(map(fmean, matrix))
    updates = list(map(fmean, zip(*matrix, strict=True)))
    overall = fmean(boards)
    return [
        v - b - u + overall
        for b, row in zip(boards, matrix, strict=True)
        for u, v in zip(updates, row, strict=True)
    ]


def fit(x, y):
    a, b = centered(x), centered(y)
    r = correlation(a, b)
    return r, 1000 * r * pstdev(b) / pstdev(a)


def omit_boards(x, y):
    slopes = [fit(x[:i] + x[i + 1 :], y[:i] + y[i + 1 :])[1] for i in range(len(x))]
    return min(slopes), max(slopes)


def report(root=card.ROOT):
    data, records = validated(card.read(root / FILE), root)
    x = [r[20:] for r in data["heights"]]
    lines = [
        "# Power and workload size at 768 tokens",
        "",
        "Seven runs used the same compiled input heights, update order and "
        "GPU assignment. "
        "Each row covers 1,440 GPU updates. Height is the variable row count of "
        "the compiled loss input. Subtract each board’s mean and each update’s "
        "mean, then add back the run mean. This removes stable board differences "
        "and variation shared across all ranks on an update.",
        "",
        "| Job | Power r | W per 1k rows | Omit one board, W per 1k | "
        "GPU activity r | Activity points per 1k |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        energy = [[r[5] / r[4] for r in ranks] for ranks in row["windows"]]
        active = [[r[7] for r in ranks] for ranks in row["windows"]]
        r, slope = fit(x, energy)
        a, pp = fit(x, active)
        low, high = omit_boards(x, energy)
        lines.append(
            f"| {row['job']} | {r:+.3f} | {slope:+.2f} | "
            f"{low:+.2f} to {high:+.2f} | {a:+.3f} | {pp:+.3f} |"
        )
    hits = [sum(c[3] for c in row) for row in records[-1]["windows"]]
    busiest = sum(sorted(hits)[-3:])
    lines.extend(
        [
            "",
            "Power uses joules from the board counter divided by update duration. "
            "GPU activity integrates the utilization gauge, which includes collective "
            "waits. The correlations are descriptive. Height varies with other input "
            "dimensions, and all runs reuse the same 180 updates.",
            "",
            f"Three boards in 9626 accounted for {busiest} of {sum(hits)} readings "
            f"({busiest / sum(hits):.1%}) at 100% activity and ≥630 W. "
            "Rank and board assignments stayed fixed. This experiment cannot "
            "separate persistent board differences from rank effects.",
            "",
            "In [an earlier trace](stack-compile-768-followup-receiver.md), "
            "the rank with the tallest input arrived last in 17 of 24 updates. "
            "The power difference can reflect a heavier workload while peers wait. "
            "Measure backward and final-rank arrival before attributing a high "
            "reading to better GPU execution.",
            "",
            "[Original board windows](stack-power-768-adds.json) · "
            "[Shape and softmax windows](stack-power-768-height.json) · "
            "[Matched training comparison](stack-softmax-768-pair.json)",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit"]:
        emit()
    elif sys.argv[1:] == ["--validate"]:
        proof, _ = validated(
            json.load(sys.stdin, object_pairs_hook=unique), private=True
        )
        print(json.dumps(proof, allow_nan=False, separators=(",", ":")))
    elif len(sys.argv) == 1:
        print(report())
    else:
        sys.exit("Expected --emit, --validate or no option")
