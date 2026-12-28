"""Offline sensitivity of gradient sync arrival to S06 size and queue lead.

Stream --emit into PYTHONPATH=candidate/src python3 -BS - 9594 9595 from
the private campaign. Locally use --analyze < capture.json > result.json
then --check < result.json to recompute the numbers and print Markdown.

Matrices are step-major, then rank-major. Each row contains valid tokens,
sync entry relative to the earliest prior sync exit, exclusive loss and
backward times, and delivery ready minus request. All times are in ns.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path
from statistics import fmean

JOBS = (9594, 9595)
SIDES = ("baseline", "candidate")
WINDOW = range(221, 330)
RANKS = range(8)
TAU = (0, 0.5, 1)
ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling"
PHASES = "zip-wide-12-suffix-phases.json"
DIMS = "4246fe9dc0f8c4c27ac37e53fe2855739262e933d8021b36335c951584479f52"
PROBES = (
    (
        9058,
        "reuse",
        4401,
        "5592fabf75d753d0d39c5d22fd9162013121c1da8cfa682440dc7fb748d63f6e",
    ),
    (
        9238,
        "compile",
        4401,
        "cd0e55212b26e84c47fa508d5843863518aae726b639593cafa08f845e7f617a",
    ),
    (
        9240,
        "compile",
        14388,
        "30e573db0d927508eb484f1f439ee7add5528bc0f9d6386a9c36a470cc2d19a2",
    ),
)


def check(ok):
    if not ok:
        raise ValueError("Inconsistent phase, queue or size evidence")


def matrix_check(rows):
    check(type(rows) is list and len(rows) == len(WINDOW))
    for batch in rows:
        check(type(batch) is list and len(batch) == len(RANKS))
        for row in batch:
            check(type(row) is list and len(row) == 5)
            check(all(type(x) is int for x in row))
            valid, entry, loss, back, offset = row
            check(0 < valid <= 384 and min(loss, back) > 0)
            check(loss + back <= entry < 3600 * 10**9 and abs(offset) < 3600 * 10**9)


def collect(report, root, jobs):
    """Run inside the original campaign against its pinned, depth-12 receiver."""
    from scripts.openbind.profiling import queue_thread

    check(jobs == JOBS and tuple(report.zip_suffix.SIDES) == SIDES)
    output = dict(proof=report.extract(root, *jobs))
    with report.clock.window():
        for side, job in zip(SIDES, jobs, strict=True):
            attempt, run = report.graph_depth.receipt_paths(
                root, side, report.zip_suffix.KEY, str(job)
            )
            _, samples, _, timed, _ = report.compare_runs.load_run(run)
            check(timed == list(report.STEPS) and output["proof"][side]["job"] == job)
            costs = [
                report.skew.intervals(record, report.energy.segments)
                for record in report.clock.check(attempt)
            ]
            deliveries = []
            for rank in RANKS:
                path = attempt / f"rank-{rank}/receiver.json"
                check(path.is_file() and path.resolve() == path)
                receipt = json.loads(
                    path.read_bytes(), object_pairs_hook=report.clock._unique
                )
                queue_thread.check_record(receipt, rank, count=200)
                deliveries.append(receipt["deliveries"]["draws"])
            rows = []
            for step in WINDOW:
                check(len(samples[step]) == len(costs) == len(RANKS))
                start = min(c[step][0] for c in costs)
                batch = []
                for rank in RANKS:
                    _, entry, cost = costs[rank][step]
                    draw = deliveries[rank][step - 201]
                    check(draw["ordinal"] == step - 200)
                    batch.append(
                        [
                            samples[step][rank]["valid_tokens"],
                            entry - start,
                            cost["loss"],
                            cost["backward"],
                            draw["ready_minus_request_ns"],
                        ]
                    )
                rows.append(batch)
            matrix_check(rows)
            output[side] = rows
    return output


def emit():
    """Inline only the existing proof reader and the narrow matrix export."""
    body, marker, _ = (
        Path(__file__)
        .with_name("zip_phase_report.py")
        .read_text()
        .partition('\nif __name__ == "__main__":')
    )
    check(marker and "def extract(" in body)
    return "\n".join(
        [
            body,
            f"JOBS, SIDES, WINDOW, RANKS = {JOBS!r}, {SIDES!r}, {WINDOW!r}, {RANKS!r}",
            *(inspect.getsource(f) for f in (check, matrix_check, collect)),
            """try:
    result = collect(sys.modules[__name__], Path.cwd(), tuple(map(int, sys.argv[1:])))
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
except Exception:
    sys.exit("Invalid phase size capture")""",
        ]
    )


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load(path, digest=None):
    from scripts.openbind.profiling.hopper_checks import unique

    data = path.read_bytes()
    check(digest is None or hashlib.sha256(data).hexdigest() == digest)
    return json.loads(data, object_pairs_hook=unique)


def calibration(root):
    from scripts.openbind.profiling import hopper_checks, hopper_size

    latest = root / "hopper-20261225"
    dims = load(root / "h100-20261223/exports/dims.json", DIMS)
    check(WINDOW == hopper_size.STEPS and RANKS == hopper_size.RANKS)
    anchors = []
    for job, kind, n, digest in PROBES:
        probe = load(latest / f"loss-{kind}-{n}.json", digest)
        check((probe["job_id"], probe["atoms"]) == (job, n))
        row = dict(job=job, atoms=n)
        if kind == "reuse":
            hopper_checks.loss_reuse(probe["records"], n)
            _, gain = hopper_size.replay(probe)
            row.update(paired_ms=gain, normalized_ms=gain)
        else:
            c = hopper_size.compiler(probe, n)
            row.update(
                paired_ms=c.saving, normalized_ms=c.normalized, cold_ms=c.cold_ms
            )
        anchors.append(row)
    return dims["S06"], anchors


def inputs(root):
    from scripts.openbind.profiling import zip_phase_summary

    proof = load(root / "hopper-20261225" / PHASES)
    zip_phase_summary.validate(proof)
    return proof, *calibration(root)


def shapes(s06, matrices):
    check(len(s06) == len(RANKS))
    check(all(set(rank) == set(map(str, WINDOW)) for rank in s06))
    sizes = []
    for i, step in enumerate(WINDOW):
        batch = []
        for r in RANKS:
            draw = s06[r][str(step)]
            n = draw["counts"]["atom_mask"]
            tokens = draw["counts"]["token_mask"]
            check(type(n) is int and n > 0 and draw["dims"]["atom_mask"] == [n])
            check(type(tokens) is int and all(a[i][r][0] == tokens for a in matrices))
            batch.append(n)
        sizes.append(batch)
    return sizes


def project(rows, sizes, anchor):
    """Accumulate the new clock lead, reselecting the latest rank each step."""
    gain = anchor["normalized_ms"]
    check(math.isfinite(gain) and gain >= 0)
    shifts, changes = [0.0] * len(TAU), [0] * len(TAU)
    fixed = []
    for batch, ns in zip(rows, sizes, strict=True):
        entry = [r[1] / 1e6 for r in batch]
        savings = [gain * (n / 4401) ** 2 for n in ns]
        check(
            all(
                0 <= d <= (r[2] + r[3]) / 1e6
                for d, r in zip(savings, batch, strict=True)
            )
        )
        last = entry.index(max(entry))
        fixed.append(savings[last])
        for i, tau in enumerate(TAU):
            prev = shifts[i]
            new = [
                t - d - min(prev, tau * prev + max(0, -r[4] / 1e6))
                for t, d, r in zip(entry, savings, batch, strict=True)
            ]
            shifts[i] = entry[last] - max(new)
            changes[i] += new.index(max(new)) != last
        check(0 <= shifts[0] <= shifts[1] <= shifts[2])
    result = []
    for tau, shift, changed in zip(TAU, shifts, changes, strict=True):
        advance = shift / len(rows)
        point = dict(tau=tau, changed=changed, ms_per_update=advance)
        if "cold_ms" in anchor:
            check(advance > 0 and anchor["cold_ms"] > 0)
            point["payback_updates"] = math.ceil(anchor["cold_ms"] / advance)
        result.append(point)
    return dict(fixed_last_ms=fmean(fixed), queue=result)


def arm(rows, sizes, anchors, evidence):
    # Correlate within updates to suppress the common per-update work.
    def centered(columns):
        values = []
        for group in columns:
            mean = fmean(group)
            values.extend(x - mean for x in group)
        return values

    x = centered([[n * n for n in ns] for ns in sizes])

    def corr(column):
        y = centered([[r[column] for r in batch] for batch in rows])
        xx = math.fsum(v * v for v in x)
        yy = math.fsum(v * v for v in y)
        check(xx * yy > 0)
        return math.fsum(a * b for a, b in zip(x, y, strict=True)) / math.sqrt(xx * yy)

    for i, phase in ((2, "loss"), (3, "backward")):
        total = sum(r[i] for batch in rows for r in batch)
        check(total <= evidence["phases"][phase]["seconds"] * 1e9 + 1)
    entry = [[r[1] for r in batch] for batch in rows]
    spread = sum(max(b) - min(b) for b in entry)
    check(spread <= evidence["sync"]["stream"]["arrival_spread_ms"] * 180e6 + 1)
    latest = [ns[b.index(max(b))] for b, ns in zip(entry, sizes, strict=True)]
    return dict(
        job=evidence["job"],
        matrix=rows,
        mean_last_n=fmean(latest),
        late_draws=sum(r[4] > 0 for batch in rows for r in batch),
        loss_r=corr(2),
        backward_r=corr(3),
        arrival_r=corr(1),
        projections=[project(rows, sizes, a) for a in anchors],
    )


def analyze(raw, proof, s06, anchors):
    check(type(raw) is dict and set(raw) == {"proof", *SIDES})
    check(
        tuple(proof[s]["job"] for s in SIDES) == JOBS
        and canonical(proof) == canonical(raw["proof"])
    )
    for side in SIDES:
        matrix_check(raw[side])
    sizes = shapes(s06, [raw[s] for s in SIDES])
    flat = [n for ns in sizes for n in ns]
    return dict(
        version=1,
        # Bind the compact result to the approved proof and every offset,
        # including offsets on ranks that never limit a projected update.
        input_sha256=list(hashlib.sha256(canonical(raw).encode()).digest()),
        first=WINDOW.start,
        last=WINDOW.stop - 1,
        rank_updates=len(flat),
        full_tokens=sum(r[0] == 384 for batch in raw["baseline"] for r in batch),
        mean_n=fmean(flat),
        min_n=min(flat),
        max_n=max(flat),
        anchors=anchors,
        **{s: arm(raw[s], sizes, anchors, proof[s]) for s in SIDES},
    )


def validate(data, proof, s06, anchors):
    raw = dict(proof=proof, **{s: data[s]["matrix"] for s in SIDES})
    check(canonical(data) == canonical(analyze(raw, proof, s06, anchors)))
    return data


def render(data):
    lines = [
        "# Size and queue sensitivity at 384 tokens",
        "",
        "## Measured windows and assumed sizes",
        "",
        "Control 9594 and retention 9595 each cover 872 rank updates on eight "
        "H100s at depth 12 in steps 221–329. All valid-token counts "
        f"match S06 by step and rank, including {data['full_tokens']} at 384 tokens. "
        "Matching counts cannot establish draw identity. We assume the same "
        f"atom-mask lengths N ({data['min_n']:,}–{data['max_n']:,}, "
        f"mean {data['mean_n']:,.1f}). Pearson correlations use N² and stream "
        "times after subtracting each update’s eight-rank mean. Times include "
        "submission gaps. Arrival is entry to gradient sync.",
        "",
        "| Job | Late draws | Mean N on last rank | Loss r | Backward r | Arrival r |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in SIDES:
        a = data[s]
        lines.append(
            f"| {a['job']} | {a['late_draws']} | {a['mean_last_n']:,.1f} | "
            f"{a['loss_r']:.3f} | {a['backward_r']:.3f} | {a['arrival_r']:.3f} |"
        )
    lines += [
        "",
        "## Projected earlier arrivals",
        "",
        "Each row scales one paired H100 saving by the squared size ratio. "
        "The compiler includes reuse. Rows are alternatives. Each τ column "
        "shows mean ms per update and how often the last rank changed in 109 "
        "updates. Fixed last holds the original rank and waits constant.",
        "",
        "| Job | Calibration N | ms at 4,401 | Fixed last | τ = 0 | τ = ½ | τ = 1 "
        "| Cold s | Payback updates by τ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for side in SIDES:
        a = data[side]
        for source, model in zip(data["anchors"], a["projections"], strict=True):
            kind = "Compile" if "cold_ms" in source else "Reuse"
            queue = model["queue"]
            cells = " | ".join(
                f"{q['ms_per_update']:.2f} ({q['changed']})" for q in queue
            )
            cold, payback = "—", "—"
            if "cold_ms" in source:
                cold = f"{source['cold_ms'] / 1000:.2f}"
                payback = " / ".join(str(q["payback_updates"]) for q in queue)
            lines.append(
                f"| {a['job']} | {kind} {source['atoms']:,} | "
                f"{source['normalized_ms']:.2f} "
                f"| {model['fixed_last_ms']:.2f} | {cells} | {cold} | {payback} |"
            )
    lines += [
        "",
        "Start with zero lead at 221. Each receiver inherits at most the previous "
        "sync advance, limited to its measured ready lead plus τ times that advance. "
        "At τ = 0 readiness stays fixed. At τ = 1 it advances with the trainer. "
        "Each step recomputes the latest arrival. Payback divides the first "
        "compiled call’s excess over its warm median by the projected mean "
        "and rounds up. These scenarios assume "
        "unchanged overlap and work outside the modeled saving. They extrapolate "
        "below 4,401 and cannot establish training throughput or numerical parity.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "analyze", "check"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    from scripts.openbind.profiling.hopper_checks import unique

    data = json.load(sys.stdin, object_pairs_hook=unique)
    sources = inputs(args.root)
    if args.analyze:
        print(canonical(analyze(data, *sources)))
    else:
        print(render(validate(data, *sources)))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Invalid 384 phase size evidence")
