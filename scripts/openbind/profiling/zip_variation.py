"""Descriptive checks on selected, completed 384-token wide ZIP continuations.

From the stage root, put the newest background index, newest receiver and
normalization candidate/src directories on PYTHONPATH in that order. The
original screen can still put normalization first. Feed this reader to python3 -B -
with one --run profiling/repeat-XXXXXXXX ROLE JOB per run. In the reversed
campaign receiver-2 runs first (clean-2), followed by sync-2 (clean-1).
Include both index-receiver-control and index-receiver for the background
index pair. Append -2 to both names for the index-first campaign. Both arms
are treatments. Within each pair the signed difference is indexed minus
unindexed, regardless of submission order.

Each job contributes 200 updates including warmup and 1,600 rank draws.
The loss tail uses values strictly greater than the 17th largest in that
run (up to 1%, excluding boundary ties). The capped mean is the mean of
min(preclip norm, 10). It cannot recover the reduced gradient. Signed
changes are other minus control. shared_unclipped retains draws where
both norms are <=10. A missing conditional mean or first step is null.
rank_loss compares individual draws before any averaging over ranks.
top16 means use exactly 16 values, even at ties. Placement may differ
between campaigns. No throughput or significance inference.
"""

import argparse
import json
import re
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import (
    compare_runs,
    graph_depth,
    hopper_tails,
    stack_placement,
    zip_compare,
    zip_receive,
)

require = graph_depth.require
BACKGROUND_INDEX = {
    "index-receiver": ("index-receiver-control", "index-receiver"),
    "index-receiver-2": ("index-receiver-control-2", "index-receiver-2"),
}
ROLES = {
    **{f"wide-{i}": ("wide", "candidate", f"clean-{i}") for i in (1, 2, 3)},
    "sync": ("receive", "candidate", "clean-1"),
    "receiver": ("receive", "candidate", "clean-2"),
    "sync-2": ("receive-2", "candidate", "clean-1"),
    "receiver-2": ("receive-2", "candidate", "clean-2"),
    "norm-control": ("norm", "baseline", "clean-1"),
    "norm": ("norm", "candidate", "clean-1"),
    "index-control": ("index", "baseline", "clean-1"),
    "index": ("index", "candidate", "clean-1"),
    **{
        role: (kind, side, "clean-1")
        for kind, roles in BACKGROUND_INDEX.items()
        for side, role in zip(("baseline", "candidate"), roles, strict=True)
    },
}
TREATMENTS = {"receiver", "receiver-2", "norm", "index"} | {
    role for roles in BACKGROUND_INDEX.values() for role in roles
}
RECEIVERS = {"receive", "receive-2"}


def wide_arm(root, plan, expected, run, attempt, key):
    """The original campaign has no per-arm exporter until all six finish."""
    zip_compare.check_attempt(run, attempt, key)
    require(not any(attempt.glob("rank-*/receiver.json")), "Unexpected receiver")
    data = compare_runs.load_run(run)
    audit, hashes = graph_depth.audit(attempt, run, data)
    require(audit == "audit-8047", "Wrong audit")
    config = stack_placement.runner(root, plan, run, data[0]["provenance"])
    traffic, _ = zip_receive._workers(attempt, expected)
    return data, config, hashes, traffic


def campaign(root, kind):
    plan = graph_depth.read(root / "plan.json")
    require(plan["experiment"] == "zip-wide-12", "Expected the wide decoder")
    order = [job[:2] for job in plan["jobs"]]
    if kind == "wide":
        mode = zip_compare.validate_plan(plan)
        graph_depth.sources(root, plan)
        expected = zip_compare.check_helpers(root / "candidate/src", mode.experiment)
        order.append(["analysis", "compare"])
        arm = wide_arm
    elif kind in RECEIVERS:
        reverse = kind == "receive-2"
        keys = ("clean-2", "clean-1") if reverse else ("clean-1", "clean-2")
        require(
            (
                plan.get("receiver_first") is True
                if reverse
                else "receiver_first" not in plan
            )
            and "gc_rank_sha256" not in plan
            and order == [["candidate", k] for k in keys],
            "Wrong receiver campaign or run order",
        )
        plan, expected = zip_receive._stage(root)
        arm = zip_receive._arm
    else:
        if kind == "norm":
            from scripts.openbind.profiling import zip_norm as reader
        else:
            from scripts.openbind.profiling import zip_index as reader

            # The shared index reader accepts multiple modes. Bind the role
            # to one of them before validating the staged sources and ledger.
            background = kind in BACKGROUND_INDEX
            reverse = kind == "index-receiver-2"
            require(
                ("index_receiver_384" in plan) == background
                and ("index_first" in plan) == reverse
                and plan["jobs"] == (reader.JOBS[::-1] if reverse else reader.JOBS),
                "Wrong index campaign or run order",
            )
        expected = reader.stage(root, plan)
        arm = reader.arm
    ledger = [s.split() for s in (root / "submission/ids").read_text().splitlines()]
    require(
        [r[:2] for r in ledger] == order
        and all(len(r) == 3 and re.fullmatch("[1-9][0-9]*", r[2]) for r in ledger)
        and len({r[2] for r in ledger}) == len(ledger)
        and not (root / "submission/profiles").exists(),
        "Unverified submission order",
    )
    return plan, ledger, expected, arm


def load(root, role, job, evidence):
    kind, side, key = ROLES[role]
    plan, ledger, expected, arm = evidence
    require(
        [side, key, str(job)] in ledger
        and (
            (side == "candidate" and kind in ("norm", "index", *BACKGROUND_INDEX))
            or plan["manifests"][f"{side}/core"] == graph_depth.CORE["candidate"]
        ),
        "Wrong job or core",
    )
    attempt, run = graph_depth.receipt(root, side, key, str(job))
    require(
        run.resolve() == run
        and attempt.resolve() == attempt
        and not (attempt / "verified").is_symlink(),
        "Linked attempt",
    )
    result = arm(root, plan, expected, run, attempt, key)
    if kind == "wide":
        data, config, hashes, traffic = result
    else:
        _, data, identity = result
        config = identity[2 if kind in RECEIVERS else 1]
        hashes, traffic = identity[-2:]
    summary, samples, losses, timed, lr = data
    require(
        summary["world_size"] == 8
        and summary["torch_version"] == "2.10.0+cu128"
        and summary["provenance"]["dispatch_observed"] is True
        and all(graph_depth.digest(v) for v in summary["input_hashes"].values())
        and timed == stack_placement.TIMED
        and list(samples) == list(losses) == list(lr) == list(hopper_tails.STEPS)
        and all(hopper_tails.finite(v) and v > 0 for v in lr.values())
        and all(
            m["batch_idx"] == step - 201
            and hopper_tails.finite(m["components"]["loss"])
            for step, batch in samples.items()
            for m in batch
        ),
        "Invalid rank draws or schedule",
    )
    # Within a background pair also require the same node and normalized
    # dispatch, as in zip_index.extract. Other campaigns may use other hosts.
    return (
        data,
        (config, hashes, traffic),
        identity if kind in BACKGROUND_INDEX else None,
    )


def rank_changes(control, other):
    """Measure first differences and extreme changes without rank cancellation."""
    a, x = control
    b, y = other
    keys = sorted(x)
    delta = {k: y[k] - x[k] for k in keys}
    absolute = sorted(map(abs, delta.values()), reverse=True)
    peak = max(keys, key=lambda k: abs(delta[k]))
    changed = [s for (s, _), d in delta.items() if abs(d) > 0]
    above = [s for (s, _), d in delta.items() if abs(d) > 1e-4]
    # At or below the clipping threshold the cap leaves the scalar unchanged.
    shared = [b[k] - a[k] for k in keys if max(a[k], b[k]) <= hopper_tails.THRESHOLD]
    return dict(
        rank_loss=dict(
            count=len(keys),
            changed=len(changed),
            above_1e_4=len(above),
            first_changed_step=changed[0] if changed else None,
            first_above_1e_4_step=above[0] if above else None,
            mean_absolute_delta=fmean(absolute),
            max_absolute_delta=absolute[0],
            top16_mean_absolute_delta=fmean(absolute[:16]),
            largest=dict(
                step=peak[0],
                rank=peak[1],
                control=x[peak],
                other=y[peak],
                delta=delta[peak],
            )
            if changed
            else None,
        ),
        shared_unclipped=dict(
            count=len(shared), mean_capped_delta=fmean(shared) if shared else None
        ),
    )


def summarize(runs):
    controls = [k for k in runs if k not in TREATMENTS]
    treatments = [k for k in runs if k in TREATMENTS]
    require(controls, "Need at least one completed control")
    rows, events, draws = {}, {}, {}
    for role, (job, data) in runs.items():
        _, samples, means, _, _ = data
        norms = hopper_tails.norms(samples, 8)
        losses = {k: samples[k[0]][k[1]]["components"]["loss"] for k in norms}
        draws[role] = norms, losses
        ordered = sorted(losses.values())
        cutoff = ordered[-17]
        rows[role] = dict(
            job=job,
            mean_loss=fmean(means.values()),
            max_mean_loss=max(means.values()),
            max_rank_loss=ordered[-1],
            top16_mean_rank_loss=fmean(ordered[-16:]),
            preclip=hopper_tails.stats(norms),
            loss_cutoff_exclusive=cutoff,
            loss_tail_count=sum(v > cutoff for v in losses.values()),
        )
        for k, norm in norms.items():
            if norm > hopper_tails.THRESHOLD or losses[k] > cutoff:
                row = events.setdefault(k, dict(above_clip=[], high_loss=[]))
                if norm > hopper_tails.THRESHOLD:
                    row["above_clip"].append(job)
                if losses[k] > cutoff:
                    row["high_loss"].append(job)

    def contrast(a, b):
        result = hopper_tails.compare_samples(runs[a][1][1], runs[b][1][1], 8)
        return dict(
            control=rows[a]["job"],
            other=rows[b]["job"],
            mean_capped_delta=result["candidate"]["mean_capped"]
            - result["control"]["mean_capped"],
            mean_absolute_loss_delta=result["mean_absolute_loss_delta"],
            worst_update=result["worst_update"],
            **rank_changes(draws[a], draws[b]),
        )

    indexed = []
    for kind, (control, candidate) in BACKGROUND_INDEX.items():
        require(
            (control in runs) == (candidate in runs),
            "Select both background index arms",
        )
        if control in runs:
            indexed.append(
                dict(
                    index_first=kind == "index-receiver-2",
                    **contrast(control, candidate),
                )
            )
    capped = [rows[r]["preclip"]["mean_capped"] for r in controls]
    return dict(
        samples_per_run=1600,
        updates=200,
        clip_threshold=hopper_tails.THRESHOLD,
        controls=[rows[r]["job"] for r in controls],
        treatments=[rows[r]["job"] for r in treatments],
        runs=rows,
        control_mean_capped=dict(
            min=min(capped),
            median=median(capped),
            max=max(capped),
            range=max(capped) - min(capped),
        ),
        control_pairs=[contrast(a, b) for a, b in combinations(controls, 2)],
        treatment_pairs=[contrast(a, b) for a, b in product(controls, treatments)],
        **({"index_receiver_pairs": indexed} if indexed else {}),
        locations=[dict(step=s, rank=r, **v) for (s, r), v in sorted(events.items())],
    )


def extract(stage, selections):
    stage = Path(stage).resolve()
    runs, campaigns, first = {}, {}, {}
    anchor = reference = None
    for folder, role, job in selections:
        require(
            re.fullmatch(r"profiling/repeat-[A-Za-z0-9]{8}", str(folder))
            and role in ROLES
            and role not in runs
            and re.fullmatch(r"[1-9][0-9]*", str(job))
            and int(job) not in {r[0] for r in runs.values()},
            "Invalid or repeated selection",
        )
        root = stage / folder
        kind = ROLES[role][0]
        require(root.resolve() == root, "Linked campaign")
        if kind not in campaigns:
            campaigns[kind] = root, campaign(root, kind)
        prior, evidence = campaigns[kind]
        require(prior == root, "Mixed campaigns for one role")
        data, identity, pair = load(root, role, int(job), evidence)
        if anchor is not None:
            result = compare_runs.compare(data, anchor)
            require(
                identity == reference
                and result["lr_matches"]
                and all(result["provenance_matches"].values())
                and all(result["input_matches"].values()),
                "Mismatched settings, inputs, traffic or learning rates",
            )
        else:
            anchor, reference = data, identity
        if kind in first:
            other, prior_pair = first[kind]
            require(pair == prior_pair, "Different index placement or dispatch")
            compare_runs.clean_pair(other, data)
        else:
            first[kind] = data, pair
        runs[role] = int(job), data
    return summarize(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        required=True,
        metavar=("CAMPAIGN", "ROLE", "JOB"),
        help=", ".join(ROLES),
    )
    try:
        print(json.dumps(extract(Path.cwd(), parser.parse_args().run), allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, IndexError, ArithmeticError):
        raise SystemExit("Invalid or incomplete ZIP variation evidence") from None
