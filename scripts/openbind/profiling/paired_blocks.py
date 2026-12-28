"""Sensitivity of matched wall times to contiguous pieces of the schedule.

Feed this file to PYTHONPATH=candidate/src python3 -B - CONTROL_JOB TRIAL_JOB
inside a completed comparison. Only rank time sums for contiguous blocks
and aggregates are exported. The two job arguments are always in role order.

For archived 768 receiver, BMM, gate and residual pairs, first run this file
locally with --emit-reader and stream its stdout instead. It includes the
standalone readers missing from those snapshots. The rank data and all
remaining validation dependencies still come from the original archive.
For stack-adds-pair, use the campaign's own candidate/src. Seed 43 uses its
staged stack_seed_pair reader and binds the blocks to the independent parent.
Both arms must cover all 200 updates and receiver deliveries. Only updates
221 through 400 enter blocks.

Each omission uses the same step numbers in both runs and reselects the
slowest cumulative rank independently. These are descriptive stress tests
on one fixed schedule. Omissions cannot simulate altered queue timing.
"""

import json
import math
import sys
from pathlib import Path

FIRST, COUNT, RANKS, WIDTH = 221, 180, 8, 15
BLOCKS = COUNT // WIDTH
SYNC = ("sync", "receive")
SCHEDULED = ("control", "scheduled")
ZIP = ("baseline", "candidate")
DEPTH = ("depth12", "depth16")
ADDS = ("original", "fused")
HEAD = ("original", "direct")
SLOT = ("original", "restore")
JOINT = ("original", "tiles")
INDEX = ("control", "indexed")
SEED43_RECEIPT = "a48b66a7847f7a4be56baa8bc79287d293780b3b9bc50b5b2c580f0a44acc837"
STACK = {
    "receiver-pair": SYNC,
    "stack16-delivery": SYNC,
    "stack16-adds": ADDS,
    "stack16-index": INDEX,
    "stack16-optimizer": ("compiled", "batched"),
    "bmm-pair": ("stock", "packed"),
    "gate-pair": ("unfused", "gated"),
    "residual-pair": ("plain", "fused"),
    "stack-index-pair": INDEX,
    "stack-optimizer-pair": ("compiled", "batched"),
    "stack-adds-pair": ADDS,
    "stack-head-pair": HEAD,
    "bias-norm-pair": HEAD,
    "tpf-slot-pair": SLOT,
    "stack-joint-pair": JOINT,
}


def check(condition):
    if not condition:
        raise ValueError("Unexpected matched interval evidence")


def costs(blocks, keep):
    """Return the wall seconds per update for each arm on selected blocks."""
    return [
        max(math.fsum(arm[b][r] for b in keep) for r in range(len(arm[0])))
        / (WIDTH * len(keep))
        for arm in blocks
    ]


def summarize(blocks, expected, *, world=RANKS):
    check(type(world) is int and world in (RANKS, 16))
    check(type(blocks) is list and len(blocks) == len(expected) == 2)
    for arm in blocks:
        check(type(arm) is list and len(arm) == BLOCKS)
        for row in arm:
            check(type(row) is list and len(row) == world)
            check(all(type(t) in (float, int) and 0 < t < math.inf for t in row))
    full = range(BLOCKS)
    a, b = costs(blocks, full)
    for t, ref in zip((a, b), expected, strict=True):
        check(type(ref) in (float, int) and math.isclose(t, ref, abs_tol=1e-7))
    rows = []
    for i in full:
        x, y = costs(blocks, [i])
        rows.append(
            dict(
                first=FIRST + WIDTH * i, control_s=x, trial_s=y, saved_ms=1000 * (x - y)
            )
        )
    tests = []
    for n in (1, 2):
        subset = []
        for i in range(BLOCKS - n + 1):
            x, y = costs(blocks, [j for j in full if j < i or j >= i + n])
            subset.append(
                dict(first=FIRST + i * WIDTH, trial_s=y, saved_ms=1000 * (x - y))
            )
        low = min(subset, key=lambda r: r["saved_ms"])
        tests.append(
            dict(
                omitted_updates=WIDTH * n,
                windows=len(subset),
                smallest_gain_after_omitting_from=low["first"],
                min_saved_ms=low["saved_ms"],
                max_saved_ms=max(s["saved_ms"] for s in subset),
                min_trial_s=min(s["trial_s"] for s in subset),
                max_trial_s=max(s["trial_s"] for s in subset),
            )
        )
    return dict(
        control_s=a,
        trial_s=b,
        saved_ms=(a - b) * 1000,
        throughput_pct=(a / b - 1) * 100,
        faster_blocks=sum(r["saved_ms"] > 0 for r in rows),
        blocks=rows,
        omissions=tests,
    )


def emit_reader():
    """Include the standalone validators, leaving archive imports lazy."""
    from textwrap import indent

    source = Path(__file__)
    for module in ("receiver_pair", "residual_pair", "gate_pair"):
        text = source.with_name(module + ".py").read_text()
        body, marker, _ = text.partition('\nif __name__ == "__main__":')
        check(marker and "def extract(" in body)
        print(f"def _{module}():")
        print(indent(body, "    "))
        print("    return extract")
    print(source.read_text())


def _reader(plan):
    if plan["crop"] == 768:
        case = plan["case"]
        check(case in STACK)
        if case == "stack16-delivery":
            from scripts.openbind.profiling.stack16_delivery import extract as read
        elif case == "stack16-adds":
            from scripts.openbind.profiling import adds16_pair

            adds16_pair.validate_plan(plan)
            routes = [("candidate", key) for key in adds16_pair.KEYS]
            return adds16_pair.extract, ADDS, routes
        elif case == "stack16-index":
            from scripts.openbind.profiling.index16_pair import extract as read

            if plan.get("train_seed") == 43:
                routes = [
                    ("baseline", "candidate-scale-control"),
                    ("candidate", "candidate-scale-indexed"),
                ]
                check(
                    plan.get("parent_job") == 8529
                    and plan.get("audit_job") == 9673
                    and plan["jobs"] == [[*r, "off"] for r in reversed(routes)]
                )
                return read, INDEX, routes
        elif case == "stack16-optimizer":
            from scripts.openbind.profiling.stack16_optimizer import extract as read
        elif case == "stack-index-pair":
            # Keep metrics in control → indexed order even when the trial ran first.
            routes = [
                ("baseline", "candidate-control"),
                ("candidate", "candidate-index"),
            ]
            order = [[*route, "off"] for route in routes]
            check(plan["jobs"] in (order, order[::-1]))
            if plan["jobs"] == order[::-1]:
                from scripts.openbind.profiling import stack_index_pair as reverse

                check(
                    type(plan.get("train_seed")) is int
                    and plan["train_seed"] == 42
                    and "seed_receipt_sha256" not in plan
                    and plan["jobs"] == reverse.fields()["jobs"]
                )
                return reverse.extract, INDEX, routes
            if plan.get("train_seed") == 43 or "seed_receipt_sha256" in plan:
                check(plan.get("train_seed") == 43 and plan.get("parent_job") == 9662)
                from scripts.openbind.profiling.stack_index_seed_pair import (
                    extract as read,
                )
            else:
                from scripts.openbind.profiling.stack_index_pair import extract as read
        elif case == "stack-optimizer-pair":
            from scripts.openbind.profiling.stack_optimizer_pair import extract as read

            routes = [
                ("baseline", "candidate-compiled"),
                ("candidate", "candidate-batched"),
            ]
            order = [[*route, "off"] for route in routes]
            if plan.get("train_seed") == 43 or "seed_receipt_sha256" in plan:
                # The independent trial ran first. Read the control first to
                # retain the sign of savings and the role of each rank matrix.
                check(
                    plan["jobs"] == order[::-1]
                    and plan.get("seed_receipt_sha256") == SEED43_RECEIPT
                    and all(
                        type(plan.get(k)) is int and plan[k] == v
                        for k, v in dict(
                            train_seed=43,
                            parent_job=9662,
                            audit384_job=9634,
                            audit_job=9635,
                        ).items()
                    )
                )
            else:
                check(plan["jobs"] == order and plan.get("train_seed", 42) == 42)
            return read, STACK[case], routes
        elif case == "stack-adds-pair":
            if plan.get("train_seed") == 43 or "seed_receipt_sha256" in plan:
                check(type(plan.get("train_seed")) is int and plan["train_seed"] == 43)
                from scripts.openbind.profiling.stack_seed_pair import extract as read
            else:
                from scripts.openbind.profiling.stack_adds_pair import extract as read
        elif case == "stack-head-pair":
            from scripts.openbind.profiling.stack_head_pair import extract as read
        elif case == "bias-norm-pair":
            from scripts.openbind.profiling.bias_norm_pair import extract as read
        elif case == "tpf-slot-pair":
            from scripts.openbind.profiling.tpf_slot_pair import extract as read
        elif case == "stack-joint-pair":
            if plan.get("joint_smoke_job") == 9799:
                from scripts.openbind.profiling import stack_joint_pair as dual

                # Only the trial builds. Keep control first in both arrays,
                # independent of the physical job order on each seed.
                routes = [("candidate", key) for key in dual.KEYS]
                check(type(plan["joint_smoke_job"]) is int)
                if plan.get("train_seed") == 43:
                    from scripts.openbind.profiling import (
                        stack_dual_seed_pair as second,
                    )

                    check(
                        type(plan["train_seed"]) is int
                        and plan.get("parent_job") == 9662
                        and plan.get("seed_receipt_sha256") == second.DIGEST
                        and plan["jobs"] == [[*route, "off"] for route in routes]
                    )
                    return second.extract, JOINT, routes
                check(
                    type(plan.get("train_seed")) is int
                    and plan.get("train_seed") == 42
                    and "seed_receipt_sha256" not in plan
                    and plan["jobs"] == [[*route, "off"] for route in reversed(routes)]
                )
                return dual.extract, JOINT, routes
            if plan.get("train_seed") == 43 or "seed_receipt_sha256" in plan:
                check(plan.get("train_seed") == 43 and plan.get("parent_job") == 9662)
                from scripts.openbind.profiling.stack_tri_seed_pair import (
                    extract as read,
                )
            else:
                from scripts.openbind.profiling.stack_joint_pair import extract as read
        elif case == "gate-pair":
            if embedded := globals().get("_gate_pair"):
                read = embedded()
            else:
                from scripts.openbind.profiling.gate_pair import extract as read
        elif case == "residual-pair":
            if embedded := globals().get("_residual_pair"):
                read = embedded()
            else:
                from scripts.openbind.profiling.residual_pair import extract as read
        elif embedded := globals().get("_receiver_pair"):
            read = embedded()
        else:
            from scripts.openbind.profiling.receiver_pair import extract as read

        # All compiled readers validate the plan's jobs in role order. The
        # indexed and optimizer controls live in the baseline snapshot.
        return read, STACK[case], [(side, key) for side, key, _ in plan["jobs"]]

    check(plan["crop"] == 384)
    if "zip16_depth_pair" in plan:
        from scripts.openbind.profiling import zip16_depth

        check(plan["zip16_depth_pair"] is True and plan["zip16_depths"] == [16, 12])
        # Report the incremental gain over depth 12. Depth 16 ran first.
        return (
            zip16_depth.extract,
            DEPTH,
            [(side, zip16_depth.KEY) for side in reversed(zip16_depth.SIDES)],
        )
    if "zip16_bounded" in plan:
        from scripts.openbind.profiling import zip16_receive

        check(plan["zip16_bounded"] is True and plan["zip16_receive"] is True)
        routes = [(side, zip16_receive.KEY) for side in zip16_receive.SIDES]
        return zip16_receive.extract, SYNC, routes
    if plan.get("index_pair_384") is True:
        from scripts.openbind.profiling import zip_index as reader
    elif plan.get("suffix_receiver_384") is True:
        from scripts.openbind.profiling import zip_suffix as reader
    else:
        from scripts.openbind.profiling import zip_receive as reader

        roles = SCHEDULED if "gc_counts_sha256" in plan else SYNC
        return reader.extract, roles, [("candidate", key) for key in reader.KEYS]
    # The reversed ZIP index job ledger differs from the result role order.
    return reader.extract, ZIP, [(side, reader.KEY) for side in ZIP]


def _delivery_coverage(pair, names):
    """Reconcile the staged reader's full coverage with the timed subwindow."""
    check(pair.get("updates") == 200)
    if names == ADDS and pair.get("world_size") == 16:
        check(
            pair.get("additions_smoke_job") == 9953
            and pair.get("trial_first") is True
            and pair["background_delivery"] is True
            and (pair["nodes"], pair["per_node"]) == (2, 8)
            and pair["matched_prefix_heights"] == 80
            and pair["matched_samples"] == 3200
            and pair["graphs_per_rank"] == 1
            and (pair["parent_job"], pair["audit_job"], pair["schedule_job"])
            == (8433, 8432, 9007)
            and pair["comparison"]["matched_replay_ranks"] == 16
            and pair["comparison"]["lr_updates"] == 200
            and 9953 < pair["fused"]["job"] < pair["original"]["job"]
            and "train_seed" not in pair
        )
        for name in names:
            row = pair[name]
            expected = dict(
                ranks=16,
                updates=200,
                rank_updates=3200,
                forward=76800,
                recompute=76800,
                original=0,
                fused=0,
                contiguous=0,
                strided=0,
            )
            expected[name] = 153600
            check(
                row["coverage"] == expected
                and all(type(n) is int for n in row["coverage"].values())
                and row["timed_valid_tokens"] == 1611690
                and row["receiver"]["warmup"]["deliveries"] == 320
                and row["receiver"]["timed"]["deliveries"] == 2880
            )
        return
    if names == HEAD and (
        pair.get("smoke_job") == 9696
        or any("backward" in pair[k].get("coverage", {}) for k in names)
    ):
        check(type(pair.get("smoke_job")) is int and pair["smoke_job"] == 9696)
        a, b = [pair[k]["coverage"] for k in names]
        check(a.get("recycles") == b.get("recycles"))
        for row, mode in zip((a, b), names, strict=True):
            n = row.get("recycles")
            check(type(n) is int and n == 2296)
            expected = dict(
                recycles=n,
                no_grad=48 * n,
                forward=76800,
                recompute=76800,
                backward=76800,
                original=0,
                direct=0,
                ranks=8,
                updates=200,
                rank_updates=1600,
            )
            expected[mode] = 153600 + 48 * n
            check(all(type(v) is int for v in row.values()) and row == expected)
    if names == SLOT:
        control = pair["original"]["coverage"]
        trial = pair["restore"]["coverage"]
        jobs = (pair.get("smoke_job"), pair.get("window_job"))
        check(all(type(n) is int for n in jobs))
        shared = jobs == (9675, 9677)
        check(
            (shared or jobs == (9668, 9672))
            and control.get("restored") == control.get("copy_count") == 0
            and trial.get("restored") == trial.get("released") == 96000
            and type(trial.get("copy_count")) is int
            and trial["copy_count"] == (0 if shared else 288000)
            and trial.get("min_free_bytes", 0) >= 8 * 2**30
            and trial.get("alloc_retries") == trial.get("ooms") == 0
        )
        for arm, n in ((control, 0), (trial, 288000)):
            check(
                type(arm.get("storage_rebindings")) is int
                and arm["storage_rebindings"] == n
                if shared
                else "storage_rebindings" not in arm
            )
    for name in names:
        arm = pair[name]
        counts = arm.get("coverage", {})
        receiver = arm.get("receiver", {})
        check(
            counts.get("ranks") == RANKS
            and counts.get("updates") == pair["updates"]
            and counts.get("rank_updates") == RANKS * pair["updates"]
            and receiver.get("warmup", {}).get("deliveries")
            == RANKS * (pair["updates"] - COUNT)
            and receiver.get("timed", {}).get("deliveries") == RANKS * COUNT
        )


def _seed(pair, names):
    """Bind independent seed-43 contrasts to their own coverage."""

    def counts(row, **expected):
        return all(type(row.get(k)) is int and row[k] == v for k, v in expected.items())

    fields = {"train_seed", "audit384_job", "dispatch_reference"}
    if (
        names == STACK["stack-optimizer-pair"]
        and pair.get("world_size") == 8
        and (fields.intersection(pair) or "trial_first" in pair)
    ):
        seed = dict(train_seed=43, parent_job=9662, audit_job=9635)
        control, trial = (pair[name]["job"] for name in names)
        check(
            type(control) is type(trial) is int
            and 10036 < trial < control < 10**9
            and pair.get("trial_first") is True
            and counts(
                pair,
                **seed,
                audit384_job=9634,
                dispatch_reference=9310,
                reference_job=control,
                index_smoke_job=9721,
                combined_smoke_job=9968,
                optimizer_smoke_job=10011,
                depth=8,
                world_size=8,
                updates=200,
            )
            and counts(
                pair.get("comparison", {}),
                matched_samples=1600,
                matched_rank_heights=1600,
                compiled_calls_per_run=51200,
                matched_replay_ranks=8,
                lr_updates=200,
                graphs_per_rank=1,
            )
        )
        for i, name in enumerate(names):
            row = pair[name]
            check(
                counts(
                    row,
                    first_index_calls=24,
                    first_index_groups=12,
                    first_index_completed=1,
                    first_index_splits=24,
                    first_batch_checks=12,
                    first_clip_calls=i,
                    timed_valid_tokens=820614,
                )
                and counts(
                    row.get("coverage", {}),
                    ranks=8,
                    updates=200,
                    rank_updates=1600,
                    forward=38400,
                    recompute=38400,
                    original=0,
                    strided=0,
                    contiguous=0,
                    fused=76800,
                )
                and counts(row["receiver"]["warmup"], deliveries=160)
                and counts(row["receiver"]["timed"], deliveries=1440)
            )
        return seed
    if names == INDEX and pair.get("world_size") == 16 and "train_seed" in pair:
        seed = dict(train_seed=43, parent_job=8529, audit_job=9673)
        check(
            counts(
                pair,
                **seed,
                audit384_job=8502,
                schedule_job=9130,
                smoke_job=9695,
                index_smoke_job=9891,
            )
            and pair["same_pair_placement"] is True
            and not {
                "reference_job",
                "dispatch_reference",
                "optimizer_smoke_job",
                "same_reference_placement",
                "receiver_loop",
            }.intersection(pair)
        )
        return seed
    if names in (JOINT, INDEX) and fields.intersection(pair):
        dual = names == JOINT and pair.get("smoke_job") == 9799
        smoke = (9799 if dual else 9712) if names == JOINT else 9721
        check(
            pair.get("train_seed") == 43
            and pair.get("parent_job") == 9662
            and pair.get("audit_job") == 9635
            and pair.get("audit384_job") == 9634
            and pair.get("dispatch_reference") == 9310
            and pair.get("reference_job") == pair[names[0]]["job"]
            and counts(pair, smoke_job=smoke)
            and "receiver_loop" not in pair
        )
        for i, name in enumerate(names):
            row = pair[name]
            if names == INDEX:
                check(
                    "first_clip_calls" not in row
                    and counts(
                        row,
                        first_index_calls=24 * i,
                        first_batch_checks=12 * i,
                        first_index_groups=12,
                        first_index_completed=1,
                        first_index_splits=24,
                        timed_valid_tokens=820614,
                    )
                    and row["receiver"]["timed"]["deliveries"] == 1440
                    and row["receiver"]["warmup"]["deliveries"] == 160
                )
                continue
            proof = row["coverage"]
            if dual:
                check(
                    9835 < pair["original"]["job"] < pair["tiles"]["job"]
                    and "first_clip_calls" not in row
                    and counts(row, timed_valid_tokens=820614)
                    and all(type(v) is int for v in proof.values())
                )
                if i == 0:
                    check(
                        proof
                        == dict(
                            ranks=8,
                            updates=200,
                            rank_updates=1600,
                            custom_hooks=0,
                            custom_build=0,
                        )
                    )
                else:
                    check(
                        counts(
                            proof,
                            recycles=2536,
                            attention_joint_forward=596544,
                            attention_joint_backward=166400,
                            multiplication_joint_forward=596544,
                            multiplication_backward=166400,
                            multiplication_checked_forward=0,
                        )
                    )
                continue
            check(
                "first_clip_calls" not in row
                and all(type(v) is int for v in proof.values())
                and proof["recycles"] == 2536
                and proof["forward"] == 596544
                and proof["joint_forward"] == 596544 * i
                and proof["backward"] == 166400
                and proof["checked_forward"] == 0
            )
        return dict(train_seed=43, parent_job=9662)
    if names != ADDS or not fields.intersection(pair):
        return {}

    parent = pair.get("parent_job")
    softmax = pair.get("smoke_job") == 9608
    plain = "receiver_loop" not in pair
    if plain:
        check(
            not softmax
            and parent == 9662
            and all(counts(pair[k], timed_valid_tokens=820614) for k in names)
        )
    if softmax:
        check(
            parent == 9662
            and pair.get("original_mode") == "ordered"
            and pair.get("fused_mode") == "softmax"
        )
        branches = {
            "original": dict(ordered=76800, softmax=0, strided_launches=0, backwards=0),
            "fused": dict(
                ordered=0, softmax=76800, strided_launches=76800, backwards=38400
            ),
        }
    else:
        check(not {"original_mode", "fused_mode"}.intersection(pair))
        branches = {
            k: dict(original=0, fused=0, strided=0, contiguous=0) | {k: 76800}
            for k in names
        }
    check(
        type(parent) is int
        and counts(
            pair,
            train_seed=43,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            smoke_job=9608 if softmax else 9513,
            reference_job=pair["original"]["job"],
            depth=8,
            world_size=8,
        )
        and (plain or pair["receiver_loop"] is True)
        and 9635 < parent < pair["original"]["job"] < pair["fused"]["job"]
        and counts(
            pair.get("comparison", {}),
            matched_samples=1600,
            matched_rank_heights=1600,
            compiled_calls_per_run=51200,
            matched_replay_ranks=8,
            lr_updates=200,
            graphs_per_rank=1,
        )
        and all(
            counts(pair[k], first_clip_calls=0 if plain else 1)
            and set(pair[k]["coverage"])
            == {"ranks", "updates", "rank_updates", "forward", "recompute"}
            | branches[k].keys()
            and counts(
                pair[k]["coverage"],
                forward=38400,
                recompute=38400,
                **branches[k],
            )
            for k in names
        )
    )
    return dict(train_seed=43, parent_job=parent) | (
        dict(audit_job=9635) if plain else {}
    )


def _world(pair, names):
    if names == DEPTH or "zip16_depth_pair" in pair:
        check(
            names == DEPTH
            and pair.get("zip16_depth_pair") is True
            and pair.get("zip16_bounded") is True
            and pair.get("depth_order") == [16, 12]
            and (pair["reference_job"], pair["cpu_job"]) == (9516, 9548)
            and (pair["crop"], pair["nodes"], pair["per_node"]) == (384, 2, 8)
            and pair["updates"] == 200
            and pair["matched_samples"] == 3200
            and 9548 < pair["depth16"]["job"] < pair["depth12"]["job"]
            and [pair[name]["depth"] for name in names] == [12, 16]
            and all(
                pair[name]["receiver"]["warmup"]["deliveries"] == 320
                and pair[name]["receiver"]["timed"]["deliveries"] == 2880
                for name in names
            )
        )
        return 16
    if "zip16_bounded" in pair or pair.get("world_size") == 16:
        if "zip16_bounded" in pair:
            check(
                pair["zip16_bounded"] is True
                and pair["reference_job"] == 9392
                and pair["crop"] == 384
                and pair["depth"] == 12
            )
        else:
            second = names == INDEX and "train_seed" in pair
            if not second:
                check(
                    pair.get("reference_job") == 9368 and pair.get("smoke_job") == 9367
                )
            check(
                pair["crop"] == 768
                and pair["depth"] == 8
                and pair["matched_chunk_heights"] == 3200
                and pair["compiled_calls_per_arm"] == 102400
            )
            if names == INDEX:
                # The login-side script has only the archived campaign modules.
                # Both jobs use a standard optimizer and the same background reader.
                fixed = dict(
                    nodes=2,
                    per_node=8,
                    parent_job=8433,
                    audit_job=8432,
                    schedule_job=9007,
                    index_smoke_job=9887,
                    matched_samples=3200,
                    matched_prefix_heights=80,
                    updates=200,
                    graphs_per_rank=1,
                )
                jobs = [pair[k]["job"] for k in INDEX]
                splits, tokens = 20, 1611690
                if second:
                    fixed.update(
                        _seed(pair, names), schedule_job=9130, index_smoke_job=9891
                    )
                    splits = pair["control"]["first_index_splits"]
                    tokens = 1623053
                    check(
                        type(splits) is int
                        and splits > 0
                        and splits % 2 == 0
                        and all(type(j) is int for j in jobs)
                        and 9891 < jobs[1] < jobs[0]
                    )
                else:
                    check(jobs == [9888, 9889])
                check(
                    all(
                        type(pair.get(k)) is int and pair[k] == v
                        for k, v in fixed.items()
                    )
                    and pair["background_delivery"] is True
                    and pair["comparison"]["matched_replay_ranks"] == 16
                    and pair["comparison"]["lr_updates"] == 200
                )
                for i, k in enumerate(INDEX):
                    row = pair[k]
                    if second:
                        counters = dict(
                            first_index_splits=splits,
                            first_index_groups=splits // 2,
                            first_index_completed=1,
                            first_batch_checks=i * (splits // 2),
                        )
                        check(
                            all(
                                type(row.get(key)) is int and row[key] == value
                                for key, value in counters.items()
                            )
                        )
                    check(
                        type(row["first_index_calls"]) is int
                        and row["first_index_calls"] == splits * i
                        and "first_clip_calls" not in row
                        and row["timed_valid_tokens"] == tokens
                        and row["receiver"]["warmup"]["deliveries"] == 320
                        and row["receiver"]["timed"]["deliveries"] == 2880
                    )
                return 16
            if names == ADDS:
                return 16  # _delivery_coverage checks both roles and their order.
            if names == STACK["stack16-optimizer"]:
                check(
                    pair["background_delivery"] is True
                    and (pair["nodes"], pair["per_node"]) == (2, 8)
                    and pair["updates"] == 200
                    and pair["matched_samples"] == 3200
                    and pair["matched_prefix_heights"] == 80
                    and pair["graphs_per_rank"] == 1
                    and pair["comparison"]["matched_replay_ranks"] == 16
                    and 9552
                    < pair["optimizer_smoke_job"]
                    < pair["compiled"]["job"]
                    < pair["batched"]["job"]
                    and all(
                        type(pair[k]["first_clip_calls"]) is int
                        and pair[k]["first_clip_calls"] == i
                        and pair[k]["receiver"]["warmup"]["deliveries"] == 320
                        and pair[k]["receiver"]["timed"]["deliveries"] == 2880
                        for i, k in enumerate(names)
                    )
                )
                return 16
        check(
            names == SYNC
            and (pair["nodes"], pair["per_node"]) == (2, 8)
            and pair["updates"] == 200
            and pair["matched_samples"] == 3200
            and "receiver" not in pair["sync"]
            and pair["receive"]["receiver"]["warmup"]["deliveries"] == 320
            and pair["receive"]["receiver"]["timed"]["deliveries"] == 2880
        )
        return 16
    return RANKS


def extract(root, jobs):
    from scripts.openbind.profiling import compare_runs
    from scripts.openbind.summarize import read_rank

    check(
        len(jobs) == 2
        and all(type(j) is int and j > 0 for j in jobs)
        and jobs[0] != jobs[1]
    )
    plan = json.loads((root / "plan.json").read_bytes())
    check("gc_rank_sha256" not in plan)
    read, names, routes = _reader(plan)
    pair = read(root, *(jobs[::-1] if names == DEPTH else jobs))
    world = _world(pair, names)
    check(
        pair["crop"] == plan["crop"]
        and pair["world_size"] == world
        and pair["timed_updates"] == COUNT
    )
    if names in (ADDS, HEAD, JOINT, SLOT):
        _delivery_coverage(pair, names)
    seed = _seed(pair, names)
    if (
        names in (ADDS, JOINT, INDEX) or plan.get("case") == "stack-optimizer-pair"
    ) and (seed or plan.get("train_seed") == 43):
        check(seed and all(plan.get(k) == v for k, v in seed.items()))
    blocks = []
    means = []
    for job, name, (side, key) in zip(jobs, names, routes, strict=True):
        attempt = compare_runs.attempt(root, side, key)
        run = compare_runs.run_path(attempt)
        check(
            pair[name]["job"] == job
            and (attempt / "id").read_text().strip() == str(job)
        )
        means.append(pair[name]["seconds_per_update"])
        ranks = []
        for rank in range(world):
            _, updates, _, timed = read_rank(
                run / "metrics" / f"rank-{rank:05d}.jsonl", rank, world
            )
            check(timed == list(range(FIRST, FIRST + COUNT)))
            seconds = [updates[s]["seconds"] for s in timed]
            check(all(type(t) in (float, int) and 0 < t < math.inf for t in seconds))
            ranks.append(
                [math.fsum(seconds[k : k + WIDTH]) for k in range(0, COUNT, WIDTH)]
            )
        blocks.append([list(b) for b in zip(*ranks, strict=True)])
    return dict(
        crop=pair["crop"],
        jobs=list(jobs),
        rank_seconds=blocks,
        **seed,
        **summarize(blocks, means, world=world),
    )


def verify(receipt, pair):
    check(pair["crop"] in (384, 768))
    options = (SYNC, ZIP, SCHEDULED, DEPTH) if pair["crop"] == 384 else STACK.values()
    known = (*STACK.values(), ZIP, SCHEDULED, DEPTH)
    roles = {role for names in known for role in names} & pair.keys()
    names = next((names for names in options if roles == set(names)), None)
    check(names is not None)
    if names in (ADDS, HEAD, JOINT, SLOT):
        _delivery_coverage(pair, names)
    jobs = [pair[name]["job"] for name in names]
    check(len(set(jobs)) == 2 and all(type(j) is int and j > 0 for j in jobs))
    means = [pair[name]["seconds_per_update"] for name in names]
    world = _world(pair, names)
    check(pair["world_size"] == world and pair["timed_updates"] == COUNT)
    blocks = receipt["rank_seconds"]
    check(
        receipt
        == dict(
            crop=pair["crop"],
            jobs=jobs,
            rank_seconds=blocks,
            **_seed(pair, names),
            **summarize(blocks, means, world=world),
        )
    )
    return receipt


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--emit-reader"]:
            emit_reader()
            sys.exit(0)
        print(
            json.dumps(
                extract(Path.cwd(), list(map(int, sys.argv[1:]))), allow_nan=False
            )
        )
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Timing check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
