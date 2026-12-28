"""Descriptive loss and preclip variation on the 768-token compiled stack.

Emit with --emit-reader and feed stdout to PYTHONPATH=RESIDUAL/candidate/src
python3 -B -S - RECEIVER [LOOP [BMM [RESIDUAL]]] in the profiling directory.
The earlier BMM snapshot remains usable for the first three campaigns.
Arguments are campaign basenames. Each pair requires the same ordered GPUs.
Placement can differ across pairs. Only the original synchronous stack counts
as a repeated control. Changes are other minus control over all 200 updates.
Shared unclipped draws have both norms at or below 10. No gradient direction
or significance can be inferred from the logged scalars.
"""

import json
import re
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, median

if __name__ == "__main__" and sys.argv[1:] == ["--emit-reader"]:
    # Keep the residual verifier lazy for older snapshots without receiver_pair.
    from textwrap import indent

    src = Path(__file__)

    def section(name, start, end):
        text = src.with_name(name + ".py").read_text()
        return text[text.index(start) : text.index(end)]

    print("def _embedded():")
    print("    from types import SimpleNamespace")
    print("    def paired():")
    print(indent(section("receiver_pair", "import json", "\ndef extract("), "        "))
    print("        return SimpleNamespace(campaign=campaign, arm=arm, KEYS=KEYS)")
    print("    def residual():")
    print(indent(section("residual_pair", "import json", "\ndef extract("), "        "))
    print("        return SimpleNamespace(campaign=campaign, arm=arm)")
    print("    def tails():")
    print(
        indent(
            section("hopper_tails", "import argparse", "\ndef control_backend("),
            "        ",
        )
    )
    print(
        "        return SimpleNamespace(norms=norms, stats=stats, "
        "compare_samples=compare_samples, THRESHOLD=THRESHOLD)"
    )
    print("    hopper_tails = tails()")
    print(
        indent(
            section("zip_variation", "def rank_changes(", "\ndef summarize("), "    "
        )
    )
    print("    return paired(), hopper_tails, rank_changes, residual")
    print(src.read_text())
    sys.exit(0)

try:
    from scripts.openbind.profiling import compare_runs, rerun, stack_placement
    from scripts.openbind.profiling.graph_depth import require

    if embedded := globals().get("_embedded"):
        pair, tails, rank_changes, residual = embedded()
    else:
        from scripts.openbind.profiling import hopper_tails as tails
        from scripts.openbind.profiling import receiver_pair as pair
        from scripts.openbind.profiling.zip_variation import rank_changes

        def residual():
            from scripts.openbind.profiling import residual_pair

            return residual_pair
except ImportError:
    if __name__ == "__main__":
        sys.exit("Missing staged stack dependencies")
    raise


PAIRS = (
    ((9357, 9358), ("sync", "receiver")),
    ((9389, 9390), ("optimizer", "optimizer_receiver")),
    ((9409, 9410), ("stock", "packed")),
    ((9421, 9422), ("plain", "fused")),
)
CONTROLS = ("reference", "sync", "stock", "plain")
RECEIVER_READER = "5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14"


def packing_helpers(root):
    """Load the archived BMM coverage code only after campaign() checked it."""
    from unittest.mock import patch

    from scripts.openbind import profiling

    # The residual snapshot lacks both modules. Limit this import to the
    # already verified BMM source, without adding a second tree to sys.path.
    tools = root / "candidate/src/scripts/openbind/profiling"
    with patch.object(profiling, "__path__", [str(tools)]):
        from scripts.openbind.profiling import bmm_rank

    require(
        rerun.sha(Path(bmm_rank.__file__)) == rerun.BMM_RANK
        and rerun.sha(Path(bmm_rank.bmm_pack_fast.__file__)) == rerun.BMM_FAST,
        "Wrong BMM coverage helpers",
    )


def summarize(runs):
    draws, rows, events = {}, {}, {}
    for role, (job, data) in runs.items():
        _, batches, means, _, _ = data
        norms = tails.norms(batches, 8)
        losses = {k: batches[k[0]][k[1]]["components"]["loss"] for k in norms}
        draws[role] = norms, losses
        ordered = sorted(losses.values())
        cutoff = ordered[-17]  # Strict top 1%, excluding ties at the boundary.
        rows[role] = dict(
            job=job,
            mean_loss=fmean(means.values()),
            max_mean_loss=max(means.values()),
            max_rank_loss=ordered[-1],
            top16_mean_rank_loss=fmean(ordered[-16:]),
            preclip=tails.stats(norms),
            loss_cutoff_exclusive=cutoff,
            loss_tail_count=sum(x > cutoff for x in ordered),
        )
        for k, norm in norms.items():
            if norm > tails.THRESHOLD or losses[k] > cutoff:
                event = events.setdefault(k, dict(above_clip=[], high_loss=[]))
                if norm > tails.THRESHOLD:
                    event["above_clip"].append(job)
                if losses[k] > cutoff:
                    event["high_loss"].append(job)

    def contrast(left, right):
        a, x = draws[left]
        b, y = draws[right]
        sample = tails.compare_samples(runs[left][1][1], runs[right][1][1], 8)
        delta = rank_changes(draws[left], draws[right])
        shared = [k for k in a if max(a[k], b[k]) <= tails.THRESHOLD]
        if shared:
            delta["shared_unclipped"].update(
                mean_absolute_norm_delta=fmean(abs(a[k] - b[k]) for k in shared),
                mean_absolute_loss_delta=fmean(abs(x[k] - y[k]) for k in shared),
            )
        return dict(
            control=runs[left][0],
            other=runs[right][0],
            mean_capped_delta=sample["candidate"]["mean_capped"]
            - sample["control"]["mean_capped"],
            mean_absolute_loss_delta=sample["mean_absolute_loss_delta"],
            worst_update=sample["worst_update"],
            **delta,
        )

    controls = [r for r in runs if r in CONTROLS]
    treatments = [r for r in runs if r not in CONTROLS]
    capped = [rows[r]["preclip"]["mean_capped"] for r in controls]
    return dict(
        crop=768,
        ranks=8,
        updates=200,
        samples_per_run=1600,
        clip_threshold=tails.THRESHOLD,
        controls=[runs[r][0] for r in controls],
        treatments=[runs[r][0] for r in treatments],
        runs=rows,
        control_mean_capped=dict(
            min=min(capped),
            median=median(capped),
            max=max(capped),
            range=max(capped) - min(capped),
        ),
        control_pairs=[contrast(a, b) for a, b in combinations(controls, 2)],
        treatment_pairs=[contrast(a, b) for a, b in product(controls, treatments)],
        within_pairs=[contrast(a, b) for _, (a, b) in PAIRS if b in runs],
        locations=[dict(step=s, rank=r, **v) for (s, r), v in sorted(events.items())],
    )


def extract(profiling, folders):
    profiling = Path(profiling).resolve()
    require(
        1 <= len(folders) <= len(PAIRS)
        and len(set(folders)) == len(folders)
        and all(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", f) for f in folders),
        "Expected complete pairs in order",
    )
    archive = profiling.parent / rerun.PHASE_PROBE_REFERENCE
    require(
        archive.parents[3] == profiling
        and archive.resolve() == archive
        and stack_placement.REFERENCE == 9310,
        "Wrong reference",
    )
    _, reference, identity = stack_placement.arm(archive.parents[2], 9310)
    config, valid, calls, heights = identity
    require(
        all(type(v) is int and v >= 0 for v in calls.values())
        and calls.get(rerun.CLIP_CALL, 0) == 0
        and len(heights) == 8
        and all(len(h) == 200 for h in heights),
        "Incomplete reference dispatch",
    )
    runs = {"reference": (9310, reference)}
    for folder, (jobs, roles) in zip(folders, PAIRS[: len(folders)], strict=True):
        root = profiling / folder
        require(root.resolve() == root, "Linked campaign")
        reader = pair
        loop, packing = roles[0] == "optimizer", roles[0] == "stock"
        if roles[0] == "plain":
            # The residual verifier delegates to the archived receiver module.
            # Verify the same helper pinned by the kernel quality panel.
            if embedded:
                path = (
                    root / "candidate/src/scripts/openbind/profiling/receiver_pair.py"
                )
                require(
                    path.resolve() == path
                    and path.parent == Path(rerun.__file__).resolve().parent
                    and rerun.sha(path) == RECEIVER_READER,
                    "Wrong residual archive or receiver reader",
                )
            reader = residual()
            case, keys = "residual-pair", rerun.RESIDUAL_KEYS
        elif packing:
            case, keys = "bmm-pair", rerun.BMM_KEYS
        else:
            case, keys = "receiver-pair", pair.KEYS
        plan = reader.campaign(root, jobs)
        require(
            plan["case"] == case and plan.get("receiver_loop", False) is loop,
            "Unexpected variant",
        )
        if packing:
            packing_helpers(root)
        expected = identity
        if loop:
            # The paired verifier checks the extra optimizer call on both arms
            # and removes it before matching the original 9310 dispatch.
            base = calls.copy()
            base.pop(rerun.CLIP_CALL, None)
            expected = config, valid, base, heights
        hosts = []
        for key, role, job in zip(keys, roles, jobs, strict=True):
            _, data, host = reader.arm(root, plan, key, job, reference, expected)
            hosts.append(host)
            runs[role] = job, data
        require(hosts[0] == hosts[1], "Different workers")
        compare_runs.clean_pair(runs[roles[0]][1], runs[roles[1]][1])
    return summarize(runs)


if __name__ == "__main__":
    try:
        print(json.dumps(extract(Path.cwd(), sys.argv[1:]), allow_nan=False))
    except Exception:
        sys.exit("Invalid or incomplete stack variation evidence")
