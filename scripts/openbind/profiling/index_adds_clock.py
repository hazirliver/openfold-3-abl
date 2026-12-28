"""Rehearse the 44-update phase clock on batched indexing plus fusion.

The first 20 updates warm up. The final 24 record phase times and power
on eight H100s. Use the same placement and scheduler limits as 9723.
"""

import argparse
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_pair as training
from scripts.openbind.profiling import index_batch_clock as prior
from scripts.openbind.profiling import index_sync_budget as budget
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "2ee5641c89f9d64afbcd175d04e34a9f6a7403ed2f987328091b07dbdc391ecb"
PREFIX = "b1bd3676d0bd03c78b83ae854a9147a0384dffb9f815b6b886e8001498107929"
SUITE = "77c78387422a8b4e4b9e64e372305d5bd14916f216ea97659df1e6b6abbfc7c1"
TRACE = "a17ba93b060d3bff7abc93fe949ddbf6fbafaf884ef30d0d54f437ede9a114c8"
HELPERS = "1c0132de07e4f9d2c6ac13ff4254c2861e2758f2f90eda0027d9db09483c3e70"
command = prior.command
# Bind the entire export, including rank order, after two independent reads.
RESULT = "8522a098e5b701e3191a186c77fa98ecbd916aa89e5805cb62fd6e08800c723c"


def _fused_receipts(attempt):
    from scripts.openbind.profiling import adds_fast

    def unique_counts(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate counter field")
        return obj

    paths = [attempt / f"rank-{r}/fused-counts.json" for r in range(8)]
    if sorted(attempt.glob("rank-*/fused-*.json")) != paths:
        raise ValueError("Expected one fusion ledger per rank")
    calls = 0
    for rank, path in enumerate(paths):
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Unexpected ledger location")
        rows = json.loads(path.read_bytes(), object_pairs_hook=unique_counts)
        if type(rows) is not list or len(rows) != 44:
            raise ValueError("Incomplete warmup or timed steps")
        for step, row in enumerate(rows, 201):
            if not (
                type(row) is dict
                and row.keys() == {"rank", "step", "proof"}
                and type(row["rank"]) is type(row["step"]) is int
                and (row["rank"], row["step"]) == (rank, step)
            ):
                raise ValueError("Mismatched fusion receipt")
            calls += adds_fast.validate(row["proof"], "fused")["fused"]
    if calls != 8 * 44 * 48:
        raise ValueError("Incomplete fusion coverage")
    return calls


def stage(root):
    folder = prior.stage(Path(root))
    for src in [*rerun.adds_files(rerun.HERE, True), rerun.HERE / "adds_fast.py"]:
        dest = folder / src.name
        require(
            src.resolve(strict=True) == src
            and not dest.exists()
            and not dest.is_symlink()
        )
        shutil.copyfile(src, dest)
    require(rerun.sha(folder / "adds_fast.py") == training.base.FAST)
    helpers = '            helpers.extend((observer, HERE / "phase_energy.py"))'
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (
                helpers,
                helpers
                + f'''
            helpers.extend(adds_files(HERE, True))
            if sha(HERE / "adds_fast.py") != "{training.base.FAST}":
                raise ValueError("Unexpected additions implementation")
            helpers.append(HERE / "adds_fast.py")''',
                1,
            ),
        ],
    )
    target = "def _batch_receipts(attempt):"
    replace(
        folder / "suite.py",
        SUITE,
        [(target, inspect.getsource(_fused_receipts) + "\n\n" + target, 1)],
    )
    hook = "    suite._batch_receipts(attempt)"
    replace(
        folder / "prefix.py",
        PREFIX,
        [(hook, hook + "\n    suite._fused_receipts(attempt)", 1)],
    )
    start = '                raise ValueError("Incorrect resume")'
    tick = "            if phases and step == 244:"
    finish = "        aux_queue_clock.validate(state.phase_receipt)"
    cleanup = (
        '            if hasattr(self, "collective_tracker"):\n'
        "                self.collective_tracker.remove()"
    )
    replace(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                start,
                start
                + """
            if not (phases and aux_queue and receiver is not None
                    and trainer.global_rank == rank):
                raise ValueError("Expected receiver phase clock")
            from scripts.openbind.profiling import adds_fast
            self.fusion = adds_fast.install(pl_module.model, "fused", crop=768)
            self.fused_counts = []""",
                1,
            ),
            (
                tick,
                """            if step != 201 + len(self.fused_counts) or step > 244:
                raise ValueError("Unexpected fusion step")
            self.fused_counts.append(
                dict(rank=rank, step=step, proof=self.fusion.receipt())
            )
"""
                + tick,
                1,
            ),
            (
                finish,
                finish
                + """
        state.fusion.close()
        del state.fusion
        with (out / "fused-counts.json").open("x") as f:
            json.dump(state.fused_counts, f, allow_nan=False)""",
                1,
            ),
            (
                cleanup,
                """            if hasattr(self, "fusion"):
                self.fusion.remove()
"""
                + cleanup,
                1,
            ),
        ],
    )
    return folder


def rehearsal(folder, node):
    with patch.object(prior, "HELPERS", HELPERS):
        return prior.rehearsal(folder, node)


def emit(job):
    require(type(job) is int and (job == 100 or 9981 < job < 10**9))
    with patch.object(prior, "HELPERS", HELPERS):
        code = prior.emit()
    old = "coverage=suite._batch_receipts(attempt)"
    require(code.count(old) == 1)
    code = code.replace(old, old + ", fused_calls=suite._fused_receipts(attempt)")
    return budget.instrument(code, job)


def validate(data, job, *, fixture=False, candidate=False):
    require(
        type(job) is int
        and (job == 100 if fixture else 9981 < job < 10**9)
        and type(data) is dict
        and {"job", "fused_calls", "partition"} <= data.keys()
        and type(data["partition"]) is dict
        and data["partition"].keys() == {"groups", "steps"}
        and data["job"] == job
        and type(data["job"]) is int
        and type(data["fused_calls"]) is int
        and data["fused_calls"] == 16896
    )
    ref = {k: v for k, v in data.items() if k not in ("partition", "fused_calls")}
    if fixture:
        prior.validate(dict(ref, job=9999), 9999)
    else:
        prior.validate(ref, job)
        require(ref["coverage"] == budget.reference(9723)["coverage"])
    budget.reconcile(
        dict(job=job, source=budget.digest(ref), **data["partition"]), job, ref
    )
    if not fixture:
        require(budget.digest(data) == RESULT or (candidate is True and RESULT == ""))
    return data


def exit_spread(job, rows, partition, ref):
    """Resolve the largest sync tail into rank exits, keeping the full mean."""
    tails = [r["tail"] for r in rows]
    i = tails.index(max(tails))
    entry = ref["sensitivity"]["steps"][i]
    step = partition["steps"][i]
    require(entry["step"] == step["step"])
    exits = [
        (offset + duration) / 1e6
        for offset, duration in zip(
            entry["stream"]["offset_ns"], step["sync_ns"], strict=True
        )
    ]
    require(max(exits) == tails[i])
    rank = exits.index(max(exits))
    others = exits[:rank] + exits[rank + 1 :]
    return (
        f"| {job} | {median(tails):.2f} | {step['step']} | {rank} | "
        f"{tails[i]:.2f} | {min(others):.2f}–{max(others):.2f} | "
        f"{fmean(tails[:i] + tails[i + 1 :]):.2f} |"
    )


def report(data, job, *, fixture=False):
    """Show absolute phase timings and estimates for two separate diagnostics."""
    validate(data, job, fixture=fixture)
    partition = data["partition"]
    baseline = budget.card.read(budget.card.ROOT / f"{budget.STEM}-9723.json")
    old = budget.check(baseline, 9723)
    now = [
        budget.breakdown(s, p)
        for s, p in zip(partition["steps"], data["sensitivity"]["steps"], strict=True)
    ]
    lines = [
        "# Backward and synchronization with batched indexing and ordered additions",
        "",
        f"Job {job} verified {data['verified_draws']} draws, "
        f"{data['compiled_calls']:,} compiled calls and {data['fused_calls']:,} "
        "fused calls including recomputation. The measured window contains "
        "24 updates on eight H100s after 20 warmups.",
        "",
        "| Job | Interval | Mean ms/GPU | GPU active | Counter W | Gauge W "
        "| Full and ≥630 W |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for j, record in ((9723, baseline), (job, partition)):
        for name, label in zip(
            budget.GROUPS,
            ("Backward", "Sync before", "Sync after", "Other"),
            strict=True,
        ):
            g = record["groups"][name]
            lines.append(
                f"| {j} | {label} | {g['seconds'] * 1000 / 192:.2f} | "
                f"{g['activity_pct']:.2f}% | {g['watts']:.1f} | {g['direct_w']:.1f} "
                f"| {g['full_and_90pct']:,}/{g['samples']:,} |"
            )
    lines.extend(
        [
            "",
            "The latest rank entering gradient synchronization splits the sync "
            "window. Other includes gaps. The [earlier indexed clock]"
            "(group-index-batch-768-sync.md) ran separately. Placement and "
            "instrumentation can affect differences between jobs.",
            "",
            "## Projected time savings",
            "",
            "| Job | Last entry to last exit, ms | −2% backward, ms | "
            "Omit one update, ms | −50% sync tail, ms |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for j, rows in ((9723, old), (job, now)):
        tail = fmean(r["tail"] for r in rows)
        gain = [r["two"] for r in rows]
        omit = [fmean(gain[:i] + gain[i + 1 :]) for i in range(len(rows))]
        lines.append(
            f"| {j} | {tail:.2f} | {fmean(gain):.2f} | {min(omit):.2f}–"
            f"{max(omit):.2f} | {tail / 2:.2f} |"
        )
    lines.extend(
        [
            "",
            "Only the first time column is measured. The backward estimate "
            "reselects the latest rank after cutting each measured backward time "
            "by 2%. Omit one shows sensitivity to each update in turn. The "
            "alternative halves the whole last-entry to last-exit interval. "
            "Both assume full exposure and no overhead. Use the clean "
            "[timing pair](index-adds-768-pair.json) for speed claims.",
            "",
            "## Did the slowest exit affect every rank?",
            "",
            "Times in ms from the last entry. The median and the mean above "
            "use all 24 updates. The last column omits the single longest "
            "interval to show how much it affects the mean.",
            "",
            "| Job | Median | Longest update | Last rank | Last exit | "
            "Other seven exits | Mean without longest |",
            "|---|---:|---:|---:|---:|---:|---:|",
            exit_spread(9723, old, baseline, budget.reference(9723)),
            exit_spread(job, now, partition, data),
            "",
            "The wrapper includes local work and waiting. A delayed exit "
            "on one rank alone cannot establish the cost of communication.",
        ]
    )
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("check", "submit"):
        mode.add_argument("--" + name, action="store_true")
    for name in ("emit", "candidate-digest", "validate", "report"):
        mode.add_argument("--" + name, type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if any(
        a is not None
        for a in (args.emit, args.candidate_digest, args.validate, args.report)
    ):
        if args.node:
            cli.error("Offline extraction does not take a node")
        if args.emit is not None:
            print(emit(args.emit))
        else:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            if args.candidate_digest is not None:
                validate(data, args.candidate_digest, candidate=True)
                print(budget.digest(data))
            elif args.report is not None:
                print(report(data, args.report))
            else:
                print(
                    json.dumps(validate(data, args.validate), indent=2, allow_nan=False)
                )
        return
    if not args.node:
        cli.error("Expected one worker")
    training.evidence()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "clock")
        dry = rehearsal(folder, args.node)
        if args.check or args.submit:
            subprocess.run(
                [*command(folder, args.node), "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
