"""Compare 768 receiver board power across two additions pairs and two controls.

Pipe --emit to PYTHONPATH=profiling/repeat-AoONs8T5/candidate/src python3 -BS -
in the private stage root. Check the saved result on stdin with --validate.

Each board_updates matrix follows the anonymous board order from the power
repeat for its own placement, then updates 221..400. A board may move between
ranks across campaigns. Counts use half-open sensor windows. Full and near
means a single sample with 100% GPU activity and at least 630 W. It does not
measure tensor-core use or sustained exposure. Counter energy and integrated
gauge watts interpolate the two window edges, including for unsampled steps.

Matched summaries weight board-update cells equally. Their board and update
SDs are population spreads of the respective means. They describe variation
within a run or a right-minus-left contrast, without assigning a cause.
"""

import json
import sys
from bisect import bisect_left
from math import fsum
from pathlib import Path
from statistics import fmean, pstdev

from scripts.openbind.profiling import observations, stack_adds_pair
from scripts.openbind.summarize import compare, require

if "_load_power" in globals():
    power = globals()["_load_power"]()
else:
    from scripts.openbind.profiling import stack_power_repeat as power

RUNS = (
    *(r for r in power.RUNS if r.job in (9390, 9491, 9518, 9519)),
    power.Run(
        9588, "AoONs8T5", 1, "stack-loop-adds-768", "original", "stack-adds-pair"
    ),
    power.Run(9589, "AoONs8T5", 1, "stack-loop-adds-768", "fused", "stack-adds-pair"),
)
# No board contrast is defined for 9491 on the second placement.
PAIRS = ((9518, 9519), (9588, 9589), (9390, 9588), (9518, 9588), (9519, 9589))
COUNTS = ("samples", "full_gpu", "near_limit", "full_near_limit")
HEADER = dict(
    version=1,
    first=221,
    last=400,
    limit_w=700,
    near_w=630,
    columns=[*COUNTS, "seconds", "joules", "watts", "gpu"],
)


def emit():
    """Supply the historical power reader to the frozen timing snapshot."""
    from textwrap import indent

    source = Path(power.__file__).read_text()
    code, marker, _ = source.partition('\nif __name__ == "__main__":')
    require(marker, "Unexpected power reader")
    print("def _load_power():")
    print(indent(code, "    "))
    print("    from types import SimpleNamespace")
    print("    return SimpleNamespace(**locals())")
    print(Path(__file__).read_text())


def cells(record):
    _, steps = observations.device(record, 8)
    samples = record["samples"]
    times = [s["t"] for s in samples]
    edges = [bisect_left(times, t) for _, t in record["bounds"][20:]]
    require(all(s["limit_w"] == 700 for s in samples), "Wrong board limit")
    matrix = []
    for a, b, step in zip(edges[:-1], edges[1:], steps[20:], strict=True):
        part = samples[a:b]
        matrix.append(
            [
                len(part),
                sum(s["gpu"] == 100 for s in part),
                sum(s["watts"] >= 630 for s in part),
                sum(s["gpu"] == 100 and s["watts"] >= 630 for s in part),
                step["seconds"],
                step["joules"],
                step["watts"],
                step["gpu"],
            ]
        )
    return matrix


def _totals(rows):
    samples, full, near, both, seconds, joules, watts, gpu = zip(*rows, strict=True)
    for n, f, p, h, t, j, w, g in rows:
        require(
            all(type(v) is int for v in (n, f, p, h))
            and 0 <= h <= min(f, p)
            and f + p - h <= n
            and power.stack.number(t) > 0
            and power.stack.number(j) >= 0
            and power.stack.number(w) >= 0
            and 0 <= power.stack.number(g) <= 100 + 1e-9,
            "Bad board-update evidence",
        )
    duration = sum(seconds)
    require(duration > 0 and sum(samples) > 0, "Empty board window")
    return dict(
        samples=sum(samples),
        full_gpu=sum(full),
        near_limit=sum(near),
        full_near_limit=sum(both),
        full_near_pct=100 * sum(both) / sum(samples),
        seconds=duration,
        joules=sum(joules),
        counter_w=sum(joules) / duration,
        watts=fsum(w * t for w, t in zip(watts, seconds, strict=True)) / duration,
        gpu=fsum(g * t for g, t in zip(gpu, seconds, strict=True)) / duration,
        updates_near=sum(j / t >= 630 for j, t in zip(joules, seconds, strict=True)),
    )


def _summarize(spec, matrix, receipt, boards=None):
    require(
        type(matrix) is list
        and len(matrix) == 8
        and all(type(row) is list and len(row) == 180 for row in matrix)
        and all(type(x) is list and len(x) == 8 for row in matrix for x in row),
        "Missing board or update",
    )
    per_board = [_totals(row) for row in matrix]
    pooled = _totals([cell for row in matrix for cell in row])
    require(receipt["job"] == spec.job, "Wrong job")
    p, t = receipt["power"], receipt["telemetry"]
    require(
        p["limit_w"] == 700
        and p["updates"] == 1440
        and all(
            type(p[k]) is int and pooled[k] == p[k] for k in (*COUNTS, "updates_near")
        ),
        "Unmatched sensor counts",
    )
    power._close(pooled["joules"], t["joules"])
    power._close(max(x[5] / x[4] for row in matrix for x in row), p["max_update_w"])
    power._close(
        max(b["seconds"] for b in per_board), 180 * receipt["seconds_per_update"]
    )
    for key in ("gpu", "watts"):
        power._close(fmean(b[key] for b in per_board), t[key])
    power._close(fmean(b["counter_w"] for b in per_board), p["mean_counter_w"])
    if boards is not None:
        for a, b in zip(per_board, boards, strict=True):
            for key in (*COUNTS, "updates_near", "gpu", "watts", "counter_w"):
                power._close(a[key], b[key])
    return dict(
        job=spec.job,
        group=spec.group,
        batched=int(spec.job not in (9518, 9519)),
        fused=int(spec.role == "fused"),
        seconds_per_update=receipt["seconds_per_update"],
        pooled=pooled,
        boards=per_board,
        board_updates=matrix,
    )


def _spread(values):
    boards = list(map(fmean, values))
    updates = list(map(fmean, zip(*values, strict=True)))
    return dict(
        mean=fmean(boards),
        board_means=boards,
        board_sd=pstdev(boards),
        update_sd=pstdev(updates),
    )


def _report(runs):
    # An unobserved sample window is missing, never a negative observation.
    matrices = {r["job"]: r["board_updates"] for r in runs}
    sampled = [
        u
        for u in range(180)
        if all(board[u][0] for matrix in matrices.values() for board in matrix)
    ]
    require(sampled, "No common sampled updates")

    def balanced(right, left=None):
        def measure(fn, steps):
            return _spread(
                [
                    [
                        fn(row[u]) - (fn(matrices[left][b][u]) if left else 0)
                        for u in steps
                    ]
                    for b, row in enumerate(matrices[right])
                ]
            )

        return dict(
            full_near_pct=measure(lambda x: 100 * x[3] / x[0], sampled),
            counter_w=measure(lambda x: x[5] / x[4], range(180)),
            watts=measure(lambda x: x[6], range(180)),
        )

    for run in runs:
        run["balanced"] = balanced(run["job"])
    return dict(
        **HEADER,
        common_sampled_updates=len(sampled),
        runs=runs,
        contrasts=[dict(left=a, right=b, **balanced(b, a)) for a, b in PAIRS],
    )


def _coverage(archive):
    require(
        archive["reference_job"] == 9310
        and archive["smoke_job"] == 9513
        and archive["receiver_loop"] is True
        and archive["comparison"]["matched_replay_ranks"] == 8
        and archive["comparison"]["matched_rank_heights"] == 1600,
        "Wrong batched pair",
    )
    for spec in RUNS[-2:]:
        arm = archive[spec.role]
        expected = dict(
            ranks=8,
            updates=200,
            rank_updates=1600,
            forward=38400,
            recompute=38400,
            original=0,
            fused=0,
            strided=0,
            contiguous=0,
        )
        expected[spec.role] = 76800
        require(
            arm["job"] == spec.job
            and type(arm["first_clip_calls"]) is int
            and arm["first_clip_calls"] == 1
            and arm["receiver"]["warmup"]["deliveries"] == 160
            and arm["receiver"]["timed"]["deliveries"] == 1440
            and arm["coverage"] == expected
            and all(type(n) is int for n in arm["coverage"].values()),
            "Wrong addition or optimizer coverage",
        )


def extract(stage):
    root = Path(stage).resolve() / "profiling"
    current = stack_adds_pair.extract(root / "repeat-AoONs8T5", 9588, 9589)
    _coverage(current)
    groups, output = {}, []
    # First visits 9358 and 9490 establish the same hidden slot order as the
    # power repeat. Neither contributes a timing row to this comparison.
    for spec in (*power.RUNS, *RUNS[-2:]):
        campaign = root / ("repeat-" + spec.campaign)
        require(campaign.resolve() == campaign, "Linked campaign")
        if spec in power.RUNS:
            row, data, identity = power._run(campaign, spec, groups)
            power._check(row, spec)
            if spec == power.RUNS[0]:
                reference, original = data, identity
            require(identity == original, "Changed training configuration")
            if spec not in RUNS:
                continue
        else:
            row = current[spec.role]
            data = power.compare_runs.load_run(
                campaign / spec.side / "runs" / f"compare-turbo-768-{spec.job}"
            )
        match = compare(data, reference)
        require(match["speedup"] or match["cross_node_ratio"], "Unmatched updates")
        folder = power.compare_runs.attempt(campaign, spec.side, spec.key)
        if spec.job in (9518, 9519):
            # Recheck the old standard-optimizer arm independently of its name.
            coverage = stack_adds_pair.coverage(folder, spec.role)
            require(coverage[spec.role] == 76800, "Wrong original additions pair")
            if spec.job == 9518:
                standard = data
            else:
                require(compare(data, standard)["speedup"], "Changed assignment")
        host = (folder / "node").read_text().strip()
        require(
            host == ("worker-10" if spec.group == 1 else "worker-6"), "Wrong placement"
        )
        paths = [
            campaign / "observations" / spec.key / f"gpu-{r:05d}.json" for r in range(8)
        ]
        require(all(p.resolve() == p for p in paths), "Linked observations")
        records = [power.read(p) for p in paths]
        require(
            all(
                r["rank"] == i and r["job"] == str(spec.job)
                for i, r in enumerate(records)
            ),
            "Wrong monitor owner",
        )
        devices = tuple(r["device"] for r in records)
        order = power._placement(groups, spec.group, host, devices)
        matrix = [cells(records[devices.index(d)]) for d in order]
        output.append(_summarize(spec, matrix, row, row.get("boards")))
    return _report(output)


def validate(report, root=None):
    """Recompute every summary from the narrow matrices and archived totals."""
    from scripts.openbind.profiling import stack_receiver_variation as variation
    from scripts.openbind.profiling.hopper_checks import unique

    folder = variation.ROOT if root is None else Path(root)

    def load(name):
        return json.loads((folder / name).read_bytes(), object_pairs_hook=unique)

    old = power.validate(load("stack-compile-768-power-repeat.json"), folder)
    receipts = {r["job"]: r for r in old["runs"]}
    current = load("stack-loop-adds-768-pair.json")
    _coverage(current)
    runs = []
    for spec, row in zip(RUNS, report["runs"], strict=True):
        source = receipts.get(spec.job) or current[spec.role]
        runs.append(
            _summarize(spec, row["board_updates"], source, source.get("boards"))
        )
    variation._same(report, _report(runs))
    return report


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--emit"]:
            emit()
        else:
            if sys.argv[1:] == ["--validate"]:
                from scripts.openbind.profiling.hopper_checks import unique

                result = validate(json.load(sys.stdin, object_pairs_hook=unique))
            else:
                require(not sys.argv[1:], "Unexpected arguments")
                result = extract(Path.cwd())
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Verification failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
