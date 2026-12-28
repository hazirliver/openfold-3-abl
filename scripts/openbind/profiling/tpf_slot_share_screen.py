"""Compare read-only checkpoint reuse against the copy window and ordinary replay.

Use --emit JOB in the origin campaign, --validate JOB on its anonymous output
and --report JOB once the clock file is saved. The original 100 ms threshold
still applies to both ordinary replay controls. Phase readings include overhead.
"""

import argparse
import json
import sys
from statistics import fmean, median

from scripts.openbind.profiling import tpf_slot_arrival as arrival
from scripts.openbind.profiling import tpf_slot_decision as gate
from scripts.openbind.profiling import tpf_slot_pair_prepare as prepare
from scripts.openbind.profiling import tpf_slot_share_timing as share
from scripts.openbind.profiling.hopper_checks import require, unique

RESULT = "tpf-slot-60-share.json"
ROOT = gate.cost.ROOT


def window(job, root=ROOT):
    require(type(job) is int and job > 9675)
    data = arrival.sync.safe_read(root / RESULT)
    return share.validate_sources(share.PINS, data, job)["proof"]


def validate(data, job, root=ROOT):
    proof = window(job, root)
    require(type(data) is dict and data.keys() == {"proof", "rows"})
    require(
        arrival.sync.height.digest(data["proof"]) == arrival.sync.height.digest(proof)
    )
    return arrival._reconcile(data["rows"], proof, None)


def _windows(job, root):
    data = arrival.sync.safe_read(root / gate.SKIP)
    require(prepare.rerun.sha(root / gate.SKIP) == prepare.WINDOW)
    controls, copied = gate._windows(data, root)
    proof = window(job, root)
    trial = gate._window(proof, job, data["proof"])
    return controls, copied, trial


def eligible(job, root=ROOT):
    controls, _, trial = _windows(job, root)
    return gate._passes(controls, trial)


def _deltas(control, trial, delivery):
    deltas = []
    for a, b, d in zip(control, trial, delivery, strict=True):
        require(a[:2] == b[:2] == d[:2])
        deltas.append(arrival.estimate(a[2], b[2], d[2]))
    require(len(deltas) == 24)
    return deltas


def report(job, root=ROOT):
    controls, copied, trial = _windows(job, root)
    accepted = gate._passes(controls, trial)
    items = []
    for j in (*arrival.JOBS, job):
        proof, archived = (
            arrival._published(root, j) if j != job else (window(job, root), None)
        )
        data = arrival.sync.safe_read(root / f"tpf-slot-arrival-{j}.json")
        items.append(arrival._reconcile(data, proof, archived)["steps"])
    lines = [
        "# Sharing attention buffers on eight H100s at 768 tokens",
        "",
        "**" + ("Run" if accepted else "Defer") + " the clean timing pair.** "
        f"Require ≥{gate.TARGET_MS} ms saved in Pairformer plus backward against both "
        "ordinary replay controls, faster backward, and lower time excluding "
        "input waits and gradient sync.",
        "",
        "Measured ms per rank-update across 24 updates. The last column reselects "
        "the final rank after applying each phase difference to the original "
        "9349 delivery schedule. Positive values are savings.",
        "",
        "| Job | Pairformer | Backward | Combined | Excl. wait, sync | Active | W/GPU |"
        " Mean saved | Median saved | Steps faster | Projected last arrival saved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j, label, w, baseline in zip(
        (*arrival.JOBS, job),
        ("sync input", "delivery", "copied", "shared"),
        (*controls, copied, trial),
        items,
        strict=True,
    ):
        text = "— | — | — | —"
        if j != job:
            d = _deltas(baseline, items[-1], items[1])
            mean = fmean(x.combined for x in d)
            require(abs(mean - (w.combined - trial.combined)) < 1e-5)
            text = (
                f"{mean:+.2f} | {median(x.combined for x in d):+.2f} | "
                f"{sum(x.combined > 0 for x in d)}/24 | "
                f"{fmean(x.exposed for x in d):+.2f}"
            )
        lines.append(
            f"| [{j}](tpf-slot-arrival-{j}.json) {label} | {w.forward:.2f} | "
            f"{w.backward:.2f} | {w.combined:.2f} | {w.outside_wait_sync:.2f} | "
            f"{w.active:.1f}% | {w.watts:.0f} | {text} |"
        )
    rows = window(job, root)["slot_memory"]
    free = min(
        r[k] for r in rows for k in ("min_free_bytes", "min_reduction_free_bytes")
    )
    lines.extend(
        [
            "",
            f"[Across 44 updates]({RESULT}), "
            f"{sum(r['storage_rebindings'] for r in rows):,} buffers reused, "
            f"zero copies, {free / 2**30:.3f} GiB minimum sampled free, "
            "no allocator retries or out-of-memory events.",
            "",
            "The copied window isolates the incremental change most closely. "
            "The original controls used another worker. Delivery changes input. "
            "Projected arrivals depend on phase overlap and rank skew. A throughput "
            "claim requires a fresh pair with delivery and the same optimizer "
            "on both sides.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for flag in ("--emit", "--validate", "--report"):
        group.add_argument(flag, type=int)
    args = cli.parse_args()
    if args.emit is not None:
        require(args.emit > 9675)
        print(arrival.emit((args.emit,)))
    elif args.validate is not None:
        result = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    else:
        print(report(args.report))
