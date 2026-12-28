"""Compare the 9518/9519 additions on seed 43 with standard optimizer work.

Run with worker-N to rehearse. Only --check and --submit use the cluster.
Check the private stack_seed_pair export via --validate ORIGINAL FUSED.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_pair as reader
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import stack_seed_softmax as shared
from scripts.openbind.profiling.hopper_checks import expect, finite, require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PARENT, DIGEST = shared.PARENT, shared.DIGEST
RANK = "c18e3159524048234651a6b30b05d85426145a6915169db507abd58f5a2fe8e6"
EVIDENCE = "a316ce4ae594e62cb7f7ef141c5c55309baf1b65719f9450ec7b17a85d6ab8bf"
SHAPE = "0a6e10b249ef8516a36b1ba027e50dee01b8b47bbf5c8404a8dd8d346291f337"
SNAPSHOT = "acde7d01dd1e999e5940a90497c353b868460317a2bd30758a23baa6b73dab9b"
PLAN = "a49ec221f3cd15740fe54b10670a4924d4f80c149c2bf5fa05a07280019cd5d7"


def _overlay(src, parent, digest):
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    names = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    # Use the reproduced standard reader from 9518. Its rank executable now
    # checks the independent parent and audit instead of the old seed.
    require(rerun.sha(tools / reader.ENTRY) == RANK)
    replace(
        tools / "stack_adds_pair.py",
        seed.base.STOCK_READER,
        [(reader.original.RANK, RANK, 1)],
    )
    replace(
        tools / "stack_seed_evidence.py",
        EVIDENCE,
        [
            ("        receiver_loop=True,\n", "", 1),
            (
                'and not plan.get("stack16")',
                'and "receiver_loop" not in plan\n        and not plan.get("stack16")',
                1,
            ),
            (", rerun.CLIP_CALL]", "]", 1),
            ("calls == projected | {rerun.CLIP_CALL: 1}", "calls == projected", 1),
            ("    del calls[rerun.CLIP_CALL]\n", "", 1),
            ("without the checked clip counter", "without optimizer batching", 1),
        ],
    )
    # Excluding the verifier itself avoids a circular file digest.
    records = {name: rerun.sha(src / name) for name in names if name != reader.TOOL}
    rerun.manifest(manifest, records)
    replace(
        src / reader.TOOL,
        shared.READER,
        [
            (reader.HELPERS, rerun.sha(manifest), 1),
            (reader.RANK, RANK, 1),
            ("original.LOOP_RANK", "original.RANK", 1),
            ("rerun.STACK_LOOP_PATCH", "rerun.STACK_PLACEMENT_PATCH", 1),
            ('plan["parent_job"] > 9635', f'plan["parent_job"] == {parent}', 1),
            (
                'graph.digest(plan.get("seed_receipt_sha256"))',
                f'plan.get("seed_receipt_sha256") == "{digest}"',
                1,
            ),
            (
                "        _schedule(arm[1], archive)",
                "        _schedule(arm[1], archive)\n"
                "        # receiver_evidence required the full dispatch map to "
                "match, with no batched rescale.\n"
                '        arm[0]["first_clip_calls"] = 0',
                1,
            ),
            ("        receiver_loop=True,\n", "", 1),
        ],
    )
    rerun.manifest(manifest, records | {reader.TOOL: rerun.sha(src / reader.TOOL)})
    return rerun.sha(manifest)


def _stage(root, parent, digest):
    require(type(parent) is int and parent > 9635 and reader.graph.digest(digest))
    plan = seed.prepare(root, parent, digest, loop=False)
    manifests = plan["manifests"]
    require(
        manifests["baseline/core"] == rerun.STACK_CONTROL_CORE
        and manifests["candidate/core"] == rerun.PHASE_CORE
        and "receiver_loop" not in plan
        and plan["patch_sha256"] == rerun.STACK_PLACEMENT_PATCH
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
        and plan["launcher_sha256"] == reader.LAUNCHER
    )
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        for path, (old, _) in rerun.STACK_LOOP_CHANGES.items():
            require(rerun.sha(src / path) == old)
        manifests[side + "/helpers"] = _overlay(src, parent, digest)
    require(manifests["baseline/helpers"] == manifests["candidate/helpers"])
    reader.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def build(root):
    require(
        root.resolve(strict=True) == root
        and shared.RECEIPT.resolve(strict=True) == shared.RECEIPT
        and reader.audit._hash(reader.audit._load(shared.RECEIPT), canonical=True)
        == DIGEST
    )
    plan = _stage(root, PARENT, DIGEST)
    require(
        quality.snapshot(root) == SNAPSHOT and rerun.sha(root / "plan.json") == PLAN
    )
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            "from pathlib import Path\n"
            "from scripts.openbind.profiling import stack_seed_pair as pair\n"
            "pair.stage(Path.cwd(), pair.audit._load(Path.cwd() / 'plan.json'))",
        ],
        cwd=root,
        env={"PYTHONPATH": "candidate/src"},
        check=True,
    )
    return plan


def launcher():
    return seed.replace_once(shared.launcher(), shared.SNAPSHOT, SNAPSHOT)


def run(worker, mode):
    require(
        mode in ("dry", "check", "submit") and re.fullmatch("worker-([0-9]|10)", worker)
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(root)
        subprocess.run(
            [
                "bash",
                "-c",
                launcher(),
                str(rerun.HERE / "stack_seed_compare.sh"),
                mode,
                worker,
                str(root),
            ],
            check=True,
        )


def _numbers(value):
    if isinstance(value, dict):
        return {key: _numbers(v) for key, v in value.items()}
    require(finite(value))
    return finite


def schema(first, second):
    require(type(first) is int and type(second) is int and PARENT < first < second)
    path = shared.RECEIPT.with_name("stack-seed43-adds-768-pair.json")
    require(rerun.sha(path) == SHAPE)
    reference = reader.audit._load(path)
    del reference["receiver_loop"]
    reference["reference_job"] = first
    for name, job in zip(quality.ROLES, (first, second), strict=True):
        old = reference[name]
        arm = reference[name] = _numbers(old)
        arm.update(
            job=job,
            coverage=old["coverage"],
            first_clip_calls=0,
            timed_valid_tokens=820614,
        )
        for k in ("step", "lr", "model_entries", "adam_slots"):
            arm["checkpoint"][k] = old["checkpoint"][k]
        arm["power"].update(limit_w=700, updates=1440)
        arm["preclip"].update(count=1600, threshold=10)
        for phase, n in (("warmup", 160), ("timed", 1440)):
            arm["receiver"][phase]["deliveries"] = n
    old = reference["comparison"]
    reference["comparison"] = {
        k: v if type(v) is int and k != "worst_step" else finite for k, v in old.items()
    }
    return reference


def validate(report, first, second):
    from scripts.openbind.profiling import hopper_scorecard as card

    expect(report, schema(first, second))
    a, b = (report[k] for k in quality.ROLES)
    for arm, job in zip((a, b), (first, second), strict=True):
        card.arm(arm, job, 8, 768)
        require(
            arm["warmup_seconds"] >= arm["first_update_seconds"] > 0
            and arm["timed_seconds"]
            < arm["all_updates_seconds"]
            <= arm["timed_seconds"] + arm["warmup_seconds"] + 1e-8
            and 0 < arm["p50_max_rank_seconds"] <= arm["p95_max_rank_seconds"]
            and 0 < arm["peak_allocated_bytes"] <= arm["peak_reserved_bytes"]
            and 0 < arm["power"]["mean_counter_w"] <= arm["power"]["limit_w"]
        )
        for phase in ("warmup", "timed"):
            r = arm["receiver"][phase]
            require(type(r["ready"]) is int and 0 <= r["ready"] <= r["deliveries"])
        norm = arm["preclip"]
        require(
            0 <= norm["mean_capped"] <= min(norm["threshold"], norm["mean"])
            and norm["mean"] <= norm["maximum"]
            and 0 <= norm["median"] <= norm["p95"] <= norm["maximum"]
            and (norm["above_threshold"] > 0) == (norm["maximum"] > norm["threshold"])
        )
    c = report["comparison"]
    x, y = a["seconds_per_update"], b["seconds_per_update"]
    card.close(c["speedup"], x / y)
    card.close(c["throughput_pct"], 100 * (x / y - 1))
    card.close(c["seconds_saved_per_update"], x - y)
    card.close(c["p95_saved_s"], a["p95_max_rank_seconds"] - b["p95_max_rank_seconds"])
    card.close(
        c["all_updates_saved_s"], a["all_updates_seconds"] - b["all_updates_seconds"]
    )
    card.close(c["max_abs_mean_loss_delta"], abs(c["worst_mean_loss_delta"]))
    card.close(
        c["mean_capped_norm_delta"],
        b["preclip"]["mean_capped"] - a["preclip"]["mean_capped"],
    )
    require(
        type(c["worst_step"]) is int
        and 201 <= c["worst_step"] <= 400
        and 0 <= c["mean_abs_mean_loss_delta"] <= c["max_abs_mean_loss_delta"]
        and c["max_abs_mean_loss_delta"]
        <= abs(c["worst_step_largest_rank_delta"]) + 1e-12
        and 0 <= c["mean_abs_rank_preclip_delta"] <= c["max_abs_rank_preclip_delta"]
        and abs(c["mean_capped_norm_delta"]) <= c["mean_abs_rank_preclip_delta"] + 1e-12
        and abs(b["preclip"]["mean"] - a["preclip"]["mean"])
        <= c["mean_abs_rank_preclip_delta"] + 1e-12
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    group.add_argument("--validate", type=int, nargs=2)
    args = cli.parse_args()
    if args.validate:
        if args.worker:
            cli.error("No worker for validation")
        row = validate(json.load(sys.stdin, object_pairs_hook=unique), *args.validate)
        print(json.dumps(row, allow_nan=False, indent=2))
    else:
        if not args.worker:
            cli.error("Pass one worker")
        run(args.worker, "submit" if args.submit else "check" if args.check else "dry")
