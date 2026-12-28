"""Compare receiver runs at matched (update, rank) positions, including warmup.

Emit with --emit, then pipe to the stage root with
PYTHONPATH=profiling/repeat-YYSOKNYM/candidate/src python3 -BS -
Check saved JSON locally on stdin with --validate. No draw IDs are exported.

For the batched optimizer only, use --emit --receiver-loop and pipe from the
stage root to PYTHONPATH=profiling/repeat-AoONs8T5/candidate/src python3 -BS -
then check with --validate --receiver-loop. Jobs 9390 and 9588 share boards.
Job 9491 uses a different placement. The three control pairs share endpoints.

For direct projection stores, use --emit --head and pipe from the stage root
to PYTHONPATH=profiling/repeat-SW3UlWB1/candidate/src python3 -BS -
then check with --validate --head. All five controls use the standard
optimizer and background delivery. Only 9543 shares 9544's placement.

For joint attention tiles, use --emit --joint and pipe from the stage root
to PYTHONPATH=profiling/repeat-zFI9jDEl/candidate/src python3 -BS -
then check with --validate --joint. Control 9573 shares 9574's placement.
The other five controls are those used for the head comparison.

Deltas are right minus left. Loss distances use both individual losses and
the 200 eight-rank means. Capping each preclip norm at 10 is a scalar diagnostic.
The repeated controls share draws and one training seed. Ranges of observed
distances give descriptive context only, without a statistical decision rule.
"""

import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import receiver_pair
from scripts.openbind.summarize import compare, require

if "_load_power" in globals():
    power = globals()["_load_power"]()
else:
    from scripts.openbind.profiling import stack_power_repeat as power

ROOT = (
    Path(power.stack.__file__).resolve().parents[3]
    / "docs/research/profiling/hopper-20261225"
)
STEPS = list(range(201, 401))
N = 1600
CAP = 10
CONTROLS = dict(standard=[9358, 9490, 9518], batched=[9390, 9491])
TRIALS = ((9518, 9519),)
HEADER = dict(
    version=1,
    crop=768,
    ranks=8,
    updates=200,
    matched_samples=N,
    clip_threshold=CAP,
    controls=CONTROLS,
)
LOOP_RUNS = (
    *(s for s in power.RUNS if s.job in (9390, 9491)),
    power.Run(
        9588, "AoONs8T5", 1, "stack-loop-adds-768", "original", "stack-adds-pair"
    ),
    power.Run(9589, "AoONs8T5", 1, "stack-loop-adds-768", "fused", "stack-adds-pair"),
)
LOOP_HEADER = HEADER | dict(
    controls=dict(batched=[9390, 9491, 9588]), receiver_loop=True
)
LOOP_TRIALS = ((9588, 9589),)


class _HeadRun(power.Run):
    @property
    def side(self):
        return "baseline" if self.job == 9459 else "candidate"

    @property
    def key(self):
        if self.job == 9459:
            return "candidate-" + self.role
        return "candidate-" + self.case.split("-")[1] + "-" + self.role


HEAD_RUNS = (
    power.RUNS[0],
    _HeadRun(9459, "4CI8dLJQ", 1, "group-index-768", "control", "stack-index-pair"),
    *(s for s in power.RUNS if s.job in (9490, 9518)),
    _HeadRun(9543, "SW3UlWB1", 3, "stack-head-768", "original", "stack-head-pair"),
    _HeadRun(9544, "SW3UlWB1", 3, "stack-head-768", "direct", "stack-head-pair"),
)
HEAD_HEADER = HEADER | dict(
    controls=dict(standard=[9358, 9459, 9490, 9518, 9543]), head=True
)
HEAD_TRIALS = ((9543, 9544),)
JOINT_RUNS = (
    *HEAD_RUNS[:-1],
    _HeadRun(9573, "zFI9jDEl", 4, "stack-joint-768", "original", "stack-joint-pair"),
    _HeadRun(9574, "zFI9jDEl", 4, "stack-joint-768", "tiles", "stack-joint-pair"),
)
JOINT_HEADER = HEADER | dict(
    controls=dict(standard=[*HEAD_HEADER["controls"]["standard"], 9573]), joint=True
)
JOINT_TRIALS = ((9573, 9574),)
DISTS = (
    "mean_abs_mean_loss_delta",
    "max_abs_mean_loss_delta",
    "mean_abs_rank_loss_delta",
    "max_abs_rank_loss_delta",
    "mean_abs_rank_preclip_delta",
    "max_abs_rank_preclip_delta",
    "mean_abs_rank_capped_delta",
    "max_abs_rank_capped_delta",
    "mean_abs_unclipped_norm_delta",
    "mean_abs_unclipped_loss_delta",
)
SIGNED = ("mean_preclip_delta", "mean_capped_norm_delta", "mean_loss_delta")


def _profile(receiver_loop, head, joint=False):
    require(
        type(head) is type(receiver_loop) is type(joint) is bool
        and sum((receiver_loop, head, joint)) <= 1,
        "Choose one receipt",
    )
    if joint:
        return JOINT_RUNS, JOINT_HEADER, JOINT_TRIALS
    if head:
        return HEAD_RUNS, HEAD_HEADER, HEAD_TRIALS
    if receiver_loop:
        return LOOP_RUNS, LOOP_HEADER, LOOP_TRIALS
    return power.RUNS, HEADER, TRIALS


def emit(*, receiver_loop=False, head=False, joint=False):
    """Bundle missing verifiers without importing code from older campaigns."""
    from textwrap import indent

    _profile(receiver_loop, head, joint)
    if head:
        print("_HEAD = True")
    modules = dict(power=power)
    if joint:
        from scripts.openbind.profiling import stack_head_pair_rank

        print("_JOINT = True")
        modules["head_rank"] = stack_head_pair_rank
    if receiver_loop:
        from scripts.openbind.profiling import stack_optimizer_pair

        modules["optimizer"] = stack_optimizer_pair
    for name, module in modules.items():
        source = Path(module.__file__).read_text()
        stop = '\nif __name__ == "__main__":'
        if name == "head_rank":
            # The joint trial never imported the previous timing hooks.
            stop = "\nclass _Timing:"
        code, marker, _ = source.partition(stop)
        require(marker, "Unexpected dependency")
        print(f"def _load_{name}():")
        print(indent(code, "    "))
        print("    from types import SimpleNamespace")
        print("    return SimpleNamespace(**locals())")
    print(Path(__file__).read_text())


def _evidence(job):
    keys = ("samples", "full_near_limit", "mean_counter_w")
    return dict(
        job=job["job"],
        group=job["group"],
        **{k: job[k] for k in power.ARM},
        **{k: job["power"][k] for k in keys},
    )


def _draws(data):
    _, batches, means, _, lr = data
    require(
        list(batches) == list(means) == list(lr) == STEPS
        and all(len(batch) == 8 for batch in batches.values()),
        "Unmatched samples",
    )
    norms, losses = [], []
    for s, batch in batches.items():
        norms.extend(m["grad_norm"] for m in batch)
        values = [m["components"]["loss"] for m in batch]
        require(math.isclose(fmean(values), means[s], abs_tol=1e-12), "Loss mismatch")
        losses.extend(values)
    require(
        all(power.stack.number(x) >= 0 for x in norms)
        and all(math.isfinite(power.stack.number(x)) for x in losses),
        "Nonfinite measurements",
    )
    clipped = {i for i, x in enumerate(norms) if x > CAP}
    return norms, losses, list(means.values()), clipped


def _gaps(a, b):
    return [abs(x - y) for x, y in zip(a, b, strict=True)]


def _delta(a, b):
    return dict(
        mean_loss_delta=b["loss"]["mean"] - a["loss"]["mean"],
        mean_preclip_delta=b["preclip"]["mean"] - a["preclip"]["mean"],
        mean_capped_norm_delta=b["preclip"]["mean_capped"]
        - a["preclip"]["mean_capped"],
    )


def _pair(a, b, left, right):
    x, l, u, c = left
    y, r, v, d = right
    shared = set(range(N)) - c - d
    require(shared, "No shared unclipped draws")
    norm, loss, steps = _gaps(x, y), _gaps(l, r), _gaps(u, v)
    capped = _gaps([min(t, CAP) for t in x], [min(t, CAP) for t in y])
    return dict(
        left=a["job"],
        right=b["job"],
        **_delta(a, b),
        both_clipped=len(c & d),
        clip_disagreements=len(c ^ d),
        shared_unclipped=len(shared),
        mean_abs_mean_loss_delta=fmean(steps),
        max_abs_mean_loss_delta=max(steps),
        mean_abs_rank_loss_delta=fmean(loss),
        max_abs_rank_loss_delta=max(loss),
        mean_abs_rank_preclip_delta=fmean(norm),
        max_abs_rank_preclip_delta=max(norm),
        mean_abs_rank_capped_delta=fmean(capped),
        max_abs_rank_capped_delta=max(capped),
        mean_abs_unclipped_norm_delta=fmean(norm[i] for i in shared),
        mean_abs_unclipped_loss_delta=fmean(loss[i] for i in shared),
    )


def _ranges(pairs, control, trial, controls):
    """Keep strata distinct. Use magnitudes for changes in the signed means."""

    def distances(p):
        return {k: abs(p[k]) for k in (*DISTS, *SIGNED, "clip_disagreements")}

    result = {}
    lookup = {(p["left"], p["right"]): distances(p) for p in pairs}
    treatment = lookup[control, trial]
    for label, jobs in controls.items():
        repeats = [lookup[key] for key in combinations(jobs, 2)]
        high = {k: max(row[k] for row in repeats) for k in treatment}
        result[label] = dict(
            pairs=len(repeats),
            maximum=high,
            exceeds={k: int(treatment[k] > high[k]) for k in treatment},
        )
    return result


def _cohorts(controls):
    if len(controls) == 1:
        return controls
    return controls | {"any_control": sum(controls.values(), [])}


def _screen(draws, pairs, a, b, controls):
    x, l, _, _ = draws[a]
    y, r, _, clipped = draws[b]
    # First largest trial norm in step-major order. Remove its paired draw
    # on both sides, leaving 1,599 positions. The contribution uses all 1,600.
    peak = max(range(N), key=y.__getitem__)

    def recurrence(jobs):
        supports = [sum(i in draws[j][3] for j in jobs) for i in clipped]
        return dict(
            seen=len(clipped) - supports.count(0),
            support=[supports.count(n) for n in range(len(jobs) + 1)],
            at_peak=sum(peak in draws[j][3] for j in jobs),
        )

    def influence(left, right):
        diff = [t - s for s, t in zip(left, right, strict=True)]
        return dict(
            contribution=diff[peak] / N, without=fmean(diff[:peak] + diff[peak + 1 :])
        )

    return dict(
        control=a,
        trial=b,
        distances=_ranges(pairs, a, b, controls),
        recurrence={k: recurrence(jobs) for k, jobs in _cohorts(controls).items()},
        peak=dict(
            mean_preclip_delta=influence(x, y),
            mean_capped_norm_delta=influence(
                [min(t, CAP) for t in x], [min(t, CAP) for t in y]
            ),
            mean_loss_delta=influence(l, r),
        ),
    )


def summarize(verified, data, *, receiver_loop=False, head=False, joint=False):
    """Produce only aggregate numbers, using identical positions in all arms."""
    specs, header, trials = _profile(receiver_loop, head, joint)
    jobs = [s.job for s in specs]
    require(list(verified) == list(data) == jobs, "Wrong jobs")
    rows = {
        j: dict(**_evidence(verified[j]), **receiver_pair.tails(data[j])) for j in jobs
    }
    draws = {j: _draws(data[j]) for j in jobs}
    pairs = [
        _pair(rows[a], rows[b], draws[a], draws[b]) for a, b in combinations(jobs, 2)
    ]
    screens = [_screen(draws, pairs, a, b, header["controls"]) for a, b in trials]
    return dict(**header, runs=list(rows.values()), pairs=pairs, screens=screens)


def _loop_runs(stage):
    """Validate the three historical launcher shapes against a single 9310 run."""
    from scripts.openbind.profiling import rerun, stack_adds_pair, stack_index_pair

    if "_load_optimizer" in globals():
        optimizer = globals()["_load_optimizer"]()
    else:
        from scripts.openbind.profiling import stack_optimizer_pair as optimizer

    reference, identity = optimizer.references(stage)
    groups, verified, data, additions = {}, {}, {}, []
    for spec in LOOP_RUNS:
        root = stage / "profiling" / ("repeat-" + spec.campaign)
        require(root.resolve() == root, "Linked campaign")
        ledger = (root / "submission/ids").read_text().splitlines()
        plan = power.read(root / "plan.json")
        require(
            plan["case"] == spec.case
            and plan["manifests"]["candidate/core"] == rerun.STACK_LOOP_CORE
            and not (root / "submission/profiles").exists(),
            "Unexpected optimizer or role",
        )
        j = spec.job
        if j == 9390:
            receiver_pair.campaign(root, (9389, 9390))
            row, run, host = receiver_pair.arm(
                root, plan, spec.key, j, reference, identity
            )
        elif j == 9491:
            optimizer.stage(root, plan)
            require(
                ledger
                == [
                    "baseline candidate-compiled 9490",
                    "candidate candidate-batched 9491",
                ],
                "Unexpected optimizer ledger",
            )
            row, run, host, _ = optimizer._arm(
                root, plan, spec.key, j, reference, identity, None
            )
        else:
            if not additions:
                stack_adds_pair.preflight(root, stage)
            require(
                plan.get("receiver_loop") is True
                and ledger
                == [
                    "candidate candidate-adds-original 9588",
                    "candidate candidate-adds-fused 9589",
                ],
                "Unexpected addition roles",
            )
            result = stack_adds_pair._arm(root, plan, spec.key, j, reference, identity)
            additions.append(result)
            row, run, host, _ = result
        # The arm readers verify each device against its training record.
        # A control may have the same eight boards in a different rank order.
        directory = root / "observations" / spec.key
        sensors = [directory / f"gpu-{rank:05d}.json" for rank in range(8)]
        require(
            host == ("worker-10" if spec.group == 1 else "worker-6")
            and all(p.resolve() == p for p in sensors)
            and row["receiver"]["warmup"]["deliveries"] == 160
            and row["receiver"]["timed"]["deliveries"] == 1440,
            "Unmatched receiver or placement",
        )
        devices = tuple(power.read(p)["device"] for p in sensors)
        power._placement(groups, spec.group, host, devices)
        verified[j] = dict(row, group=spec.group)
        data[j] = run
    stack_index_pair._comparison(*additions)
    return verified, data


def _standard_identity(root, spec, data, *, joint):
    """Verify the selected pair's smoke and the historical controls' roles."""
    from scripts.openbind.profiling import compile_chunk, rerun, stack_index_pair

    plan = power.read(root / "plan.json")
    require(
        root.resolve() == root
        and "receiver_loop" not in plan
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
        and plan["manifests"][spec.side + "/core"] == rerun.PHASE_CORE
        and plan["receiver_sha256"] == rerun.RECEIVER_SHA256,
        "Wrong standard receiver variant",
    )
    if spec.job == 9358:
        receiver_pair.campaign(root, (9357, 9358))
    elif spec.job == 9459:
        stack_index_pair.stage(root, plan)
    elif spec.job == 9518:
        # This control ran with per-update observers. Require original additions
        # on every visit, including recomputation, without importing its runner.
        folder = power.compare_runs.attempt(root, spec.side, spec.key)
        proof = dict(
            version=1,
            crop=768,
            mode="original",
            forward=24,
            recompute=24,
            original=48,
            strided=0,
            contiguous=0,
            fused=0,
        )
        for rank in range(8):
            path = folder / f"rank-{rank}/adds-counts.json"
            require(path.resolve() == path, "Linked addition receipt")
            _same(
                power.read(path), [dict(rank=rank, step=s, proof=proof) for s in STEPS]
            )
    elif spec.job == 9543 and joint:
        if "_load_head_rank" in globals():
            worker = globals()["_load_head_rank"]()
        else:
            from scripts.openbind.profiling import stack_head_pair_rank as worker

        folder = power.compare_runs.attempt(root, spec.side, spec.key)
        for rank in range(8):
            path = folder / f"rank-{rank}/head-counts.json"
            require(path.resolve() == path, "Linked head receipt")
            rows = power.read(path)
            worker.validate(rows, rank, "original")
            _same(
                [row["proof"]["recycles"] for row in rows],
                [batch[rank]["recycles"] for batch in data[1].values()],
            )
    elif spec.job == 9543:
        from scripts.openbind.profiling import stack_head_pair

        stack_head_pair.extract(root, 9543, 9544)
    elif spec.job == 9573:
        from scripts.openbind.profiling import stack_joint_pair

        stack_joint_pair.extract(root, 9573, 9574)
    run = root / spec.side / "runs" / f"compare-turbo-768-{spec.job}"
    paths = [run / f"chunk-{rank:05d}.json" for rank in range(8)]
    require(
        sorted(run.glob("chunk-*.json")) == paths
        and all(p.resolve() == p for p in paths),
        "Bad chunk coverage",
    )
    return [
        compile_chunk.validate(power.read(path), rank, smoke=False)
        for rank, path in enumerate(paths)
    ]


def extract(stage, *, receiver_loop=False, head=False, joint=False):
    specs, _, _ = _profile(receiver_loop, head, joint)
    if receiver_loop:
        verified, data = _loop_runs(Path(stage).resolve())
        # Each of the four role readers checked the complete 9310 identity.
        return summarize(verified, data, receiver_loop=True)
    groups, verified, data, identities = {}, {}, {}, {}
    for spec in specs:
        root = Path(stage).resolve() / "profiling" / ("repeat-" + spec.campaign)
        j = spec.job
        verified[j], data[j], identities[j] = power._run(root, spec, groups)
        power._check(verified[j], spec)
        if head or joint:
            identities[j] = (
                *identities[j],
                _standard_identity(root, spec, data[j], joint=joint),
            )
            require(
                groups[spec.group][0]
                == {1: "worker-10", 2: "worker-6", 3: "worker-4", 4: "worker-9"}[
                    spec.group
                ],
                "Unexpected placement",
            )
    for a, b in combinations(data, 2):
        paired = compare(data[b], data[a])
        require(
            identities[b] == identities[a]
            and all(paired["input_matches"].values())
            and all(paired["provenance_matches"].values())
            and paired["lr_matches"]
            and (paired["speedup"] or paired["cross_node_ratio"]),
            "Unmatched workload or provenance",
        )
    return summarize(verified, data, head=head, joint=joint)


def _same(row, expected):
    if type(expected) is dict:
        require(
            type(row) is dict and row.keys() == expected.keys(), "Wrong receipt fields"
        )
        for k, v in expected.items():
            _same(row[k], v)
    elif type(expected) is list:
        require(type(row) is list, "Wrong receipt format")
        for actual, wanted in zip(row, expected, strict=True):
            _same(actual, wanted)
    elif type(expected) in (int, bool, str):
        require(type(row) is type(expected) and row == expected, "Wrong count")
    else:
        power._close(row, expected)


def _check_pair(p, a, b):
    counts = [r["preclip"]["above_threshold"] for r in (a, b)]
    both = p["both_clipped"]
    require(type(both) is int and 0 <= both <= min(counts), "Bad shared count")
    expected = dict(
        left=a["job"],
        right=b["job"],
        **_delta(a, b),
        both_clipped=both,
        clip_disagreements=sum(counts) - 2 * both,
        shared_unclipped=N - sum(counts) + both,
    )
    _same({k: p[k] for k in expected}, expected)
    require(
        p.keys() == {*expected, *DISTS}
        and all(power.stack.number(p[k]) >= 0 for k in DISTS),
        "Invalid distance",
    )
    for k in ("mean_loss", "rank_loss", "rank_preclip", "rank_capped"):
        require(
            p[f"mean_abs_{k}_delta"] <= p[f"max_abs_{k}_delta"] + 1e-12, "Bad maximum"
        )
    for k, t in (
        ("mean_loss", "loss"),
        ("rank_preclip", "preclip"),
        ("rank_capped", "capped_norm"),
    ):
        require(
            abs(p[f"mean_{t}_delta"]) <= p[f"mean_abs_{k}_delta"] + 1e-12, "Bad mean"
        )
    require(
        p["max_abs_rank_capped_delta"] <= CAP
        and p["mean_abs_rank_capped_delta"] <= p["mean_abs_rank_preclip_delta"] + 1e-12
        and p["mean_abs_mean_loss_delta"] <= p["mean_abs_rank_loss_delta"] + 1e-12,
        "Bad absolute distances",
    )
    for k in ("norm", "loss"):
        lower = p[f"mean_abs_unclipped_{k}_delta"] * p["shared_unclipped"] / N
        key = "capped" if k == "norm" else "loss"
        require(lower <= p[f"mean_abs_rank_{key}_delta"] + 1e-12, "Bad shared subset")


def _check_screen(s, pairs, rows, a, b, controls=CONTROLS):
    lookup = {(p["left"], p["right"]): p for p in pairs}
    p = lookup[a, b]
    _same(
        {k: v for k, v in s.items() if k not in ("recurrence", "peak")},
        dict(control=a, trial=b, distances=_ranges(pairs, a, b, controls)),
    )
    rec = s["recurrence"]
    cohorts = _cohorts(controls)
    require(
        rec.keys() == cohorts.keys() and s["peak"].keys() == set(SIGNED), "Bad screen"
    )
    count = rows[b]["preclip"]["above_threshold"]
    for label, jobs in cohorts.items():
        item = rec[label]
        hist = item["support"]
        shared = [lookup[j, b]["both_clipped"] for j in jobs]
        require(
            len(hist) == len(jobs) + 1
            and all(type(n) is int and n >= 0 for n in hist)
            and sum(hist) == count
            and sum(i * n for i, n in enumerate(hist)) == sum(shared)
            and max(shared) <= count - hist[0] <= sum(shared)
            and type(item["at_peak"]) is int
            and 0 <= item["at_peak"] <= len(jobs)
            and (not count or hist[item["at_peak"]] > 0),
            "Bad recurrence",
        )
        _same(item, dict(seen=count - hist[0], support=hist, at_peak=item["at_peak"]))
    if len(controls) > 1:
        seen = [rec[k]["seen"] for k in controls]
        require(
            max(seen) <= rec["any_control"]["seen"] <= sum(seen)
            and rec["any_control"]["at_peak"]
            == sum(rec[k]["at_peak"] for k in controls),
            "Bad control overlap",
        )
    for k, item in s["peak"].items():
        require(item.keys() == {"contribution", "without"}, "Bad peak")
        power._close(item["contribution"] + (N - 1) / N * item["without"], p[k])
    peak = rows[b]["preclip"]["maximum"]
    control = peak - N * s["peak"]["mean_preclip_delta"]["contribution"]
    require(
        -1e-10 <= control <= rows[a]["preclip"]["maximum"] + 1e-10,
        "Invalid paired peak",
    )
    power._close(
        s["peak"]["mean_capped_norm_delta"]["contribution"],
        (min(peak, CAP) - min(control, CAP)) / N,
    )


def _envelope(archive, smoke):
    require(
        archive["reference_job"] == 9310
        and archive["smoke_job"] == smoke
        and (archive["world_size"], archive["crop"], archive["depth"]) == (8, 768, 8)
        and (archive["updates"], archive["timed_updates"]) == (200, 180),
        "Wrong compiled comparison",
    )
    comparison = archive["comparison"]
    _same(
        [
            comparison[k]
            for k in (
                "matched_samples",
                "matched_rank_heights",
                "lr_updates",
                "compiled_calls_per_run",
                "graphs_per_rank",
                "matched_replay_ranks",
            )
        ],
        [N, N, 200, 51200, 1, 8],
    )


def _standard_controls(previous):
    historical = previous["controls"]["standard"]
    controls = {r["job"]: r for r in previous["runs"] if r["job"] in historical}
    distances = {
        (p["left"], p["right"]): p
        for p in previous["pairs"]
        if p["left"] in historical and p["right"] in historical
    }
    return controls, distances


def _standard_arm(archive, spec):
    arm = archive[spec.role]
    _same(
        [
            arm["job"],
            arm["receiver"]["warmup"]["deliveries"],
            arm["receiver"]["timed"]["deliveries"],
        ],
        [spec.job, 160, 1440],
    )
    return dict(
        **_evidence(dict(arm, group=spec.group)),
        loss=arm["loss"],
        preclip=arm["preclip"],
    )


def _head_receipts(root, load):
    from scripts.openbind.profiling import stack_head_pair_rank as rank
    from scripts.openbind.profiling.hopper_flops import SCHEDULES

    previous = validate(load("stack-variation-768-receiver.json"), root)
    controls, distances = _standard_controls(previous)
    archive = load("stack-head-768-pair.json")
    index = load("group-index-768-pair.json")
    _envelope(archive, 9530)
    _envelope(index, 9452)
    require(
        "receiver_loop" not in archive and "receiver_loop" not in index,
        "Wrong optimizer",
    )
    _same([index["indexed"]["job"], index["control"]["first_index_calls"]], [9460, 0])
    for spec in HEAD_RUNS:
        if spec.job in controls:
            continue
        controls[spec.job] = _standard_arm(index if spec.job == 9459 else archive, spec)
        if spec.job != 9459:
            steps = [rank._counts(spec.role, int(r)) for r in SCHEDULES[42]]
            coverage = {k: 8 * sum(step[k] for step in steps) for k in rank.FIELDS}
            _same(
                archive[spec.role]["coverage"],
                dict(ranks=8, updates=200, rank_updates=N, **coverage),
            )
    return [controls[s.job] for s in HEAD_RUNS], distances, archive["comparison"]


def _joint_receipts(root, load):
    from scripts.openbind.profiling.hopper_flops import SCHEDULES

    previous = validate(load("stack-variation-768-head.json"), root, head=True)
    controls, distances = _standard_controls(previous)
    archive = load("stack-joint-768-pair.json")
    _envelope(archive, 9571)
    require("receiver_loop" not in archive, "Wrong optimizer")
    recycles = 8 * sum(map(int, SCHEDULES[42]))
    passes = recycles + 2 * N
    for spec in JOINT_RUNS[-2:]:
        controls[spec.job] = _standard_arm(archive, spec)
        _same(
            archive[spec.role]["coverage"],
            dict(
                ranks=8,
                updates=200,
                rank_updates=N,
                recycles=recycles,
                forward=104 * passes,
                backward=104 * N,
                stock16_forward=16 * passes,
                stock16_backward=16 * N,
                joint_forward=104 * passes if spec.role == "tiles" else 0,
                joint_backward=104 * N if spec.role == "tiles" else 0,
            ),
        )
    return [controls[s.job] for s in JOINT_RUNS], distances, archive["comparison"]


def _loop_receipts(root, load):
    """Reuse the previous verified control distance and the new additions pair."""
    previous = validate(load("stack-variation-768-receiver.json"), root)
    controls = [r for r in previous["runs"] if r["job"] in (9390, 9491)]
    (distance,) = [
        p for p in previous["pairs"] if (p["left"], p["right"]) == (9390, 9491)
    ]
    archive = load("stack-loop-adds-768-pair.json")
    require(archive["receiver_loop"] is True, "Wrong optimizer")
    _envelope(archive, 9513)
    for spec in LOOP_RUNS[2:]:
        arm = archive[spec.role]
        _same(
            [
                arm["job"],
                arm["first_clip_calls"],
                arm["receiver"]["warmup"]["deliveries"],
                arm["receiver"]["timed"]["deliveries"],
            ],
            [spec.job, 1, 160, 1440],
        )
        coverage = dict(
            ranks=8,
            updates=200,
            rank_updates=N,
            forward=38400,
            recompute=38400,
            original=0,
            fused=0,
            strided=0,
            contiguous=0,
        )
        coverage[spec.role] = 76800
        _same(arm["coverage"], coverage)
        controls.append(
            dict(
                **_evidence(dict(arm, group=spec.group)),
                loss=arm["loss"],
                preclip=arm["preclip"],
            )
        )
    return controls, {(9390, 9491): distance}, archive["comparison"]


def validate(result, root=ROOT, *, receiver_loop=False, head=False, joint=False):
    """Reconcile published hardware, tails, within-pair deltas and overlap."""
    from scripts.openbind.profiling.hopper_checks import unique

    def load(name):
        return json.loads((root / name).read_bytes(), object_pairs_hook=unique)

    _, header, trials = _profile(receiver_loop, head, joint)
    _same(
        {k: v for k, v in result.items() if k not in ("runs", "pairs", "screens")},
        header,
    )
    rows, known, distances = {}, {}, {}
    if receiver_loop or head or joint:
        receipts = (
            _joint_receipts if joint else _head_receipts if head else _loop_receipts
        )
        expected, distances, comparison = receipts(root, load)
        _same(result["runs"], expected)
        rows = {r["job"]: r for r in expected}
        known[trials[0]] = comparison
    else:
        verified = power.validate(load("stack-compile-768-power-repeat.json"), root)[
            "runs"
        ]
        for row, run, spec in zip(result["runs"], verified, power.RUNS, strict=True):
            archived = load(spec.source + "-pair.json")
            arm = archived[spec.role]
            _same(row, dict(**_evidence(run), preclip=arm["preclip"], loss=arm["loss"]))
            rows[spec.job] = row
            if spec.role in ("batched", "fused"):
                left = "compiled" if spec.role == "batched" else "original"
                known[archived[left]["job"], spec.job] = archived["comparison"]
        previous = load("stack-variation-768-9422.json")
    pairs = result["pairs"]
    for p, (a, b) in zip(pairs, combinations(rows, 2), strict=True):
        _check_pair(p, rows[a], rows[b])
        if (a, b) in known:
            ref = known[a, b]
            for k in (
                "mean_abs_mean_loss_delta",
                "max_abs_mean_loss_delta",
                "mean_abs_rank_preclip_delta",
                "max_abs_rank_preclip_delta",
                "mean_capped_norm_delta",
            ):
                power._close(p[k], ref[k])
        if (a, b) in distances:
            _same(p, distances[a, b])
        if (a, b) == (9358, 9390):
            _same(
                p["both_clipped"],
                sum({a, b} <= set(e["above_clip"]) for e in previous["locations"]),
            )
    for s, (a, b) in zip(result["screens"], trials, strict=True):
        _check_screen(s, pairs, rows, a, b, header["controls"])
    return result


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        loop = "_load_optimizer" in globals()
        head = "_HEAD" in globals()
        joint = "_JOINT" in globals()
        if args[-1:] == ["--receiver-loop"]:
            args.pop()
            loop = True
        elif args[-1:] == ["--head"]:
            args.pop()
            head = True
        elif args[-1:] == ["--joint"]:
            args.pop()
            joint = True
        if args == ["--emit"]:
            emit(receiver_loop=loop, head=head, joint=joint)
        else:
            if args == ["--validate"]:
                from scripts.openbind.profiling.hopper_checks import unique

                report = validate(
                    json.load(sys.stdin, object_pairs_hook=unique),
                    receiver_loop=loop,
                    head=head,
                    joint=joint,
                )
            else:
                require(not args, "Wrong arguments")
                report = extract(Path.cwd(), receiver_loop=loop, head=head, joint=joint)
            print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Verification failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
