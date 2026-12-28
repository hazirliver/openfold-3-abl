"""Print an offline H100 scorecard beside the published numeric receipts.

Run python3 -BS -m scripts.openbind.profiling.hopper_scorecard from the repository
root. Save stdout in docs/research/profiling/hopper-20261225 to keep links local.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from scripts.openbind.profiling.hopper_checks import expect, unique

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
ALLOCATIONS = "scorecard-allocations.json"


class Pair(NamedTuple):
    timing: str
    jobs: tuple
    roles: tuple
    name: str
    context: str
    panel: str = ""
    ranks: int = 8
    optional: bool = False
    loop: bool = False
    parent: int = 0

    @property
    def quality(self):
        return (self.panel or self.timing) + "-quality.json"

    @property
    def reuse(self):
        return self.timing in REUSE_PAIRS

    @property
    def softmax(self):
        return self.panel == SOFTMAX or self == SEED_SOFTMAX


# Jobs are always control, trial, independently of submission order.
DELIVERY = ("sync", "receive")
DEPTH = ("depth12", "depth16")
DEPTH_STEM = "zip16-bounded-depth"
GC = ("control", "scheduled")
RETENTION = ("baseline", "candidate")
RETAINED_INDEX = Pair(
    "zip-index-384-retained",
    (10060, 10061),
    RETENTION,
    "Batch index checks",
    "Delivery + scheduled GC · retain final 16 blocks",
    optional=True,
)
REUSE_PAIRS = ("zip-wide-12-reuse", "zip-wide-12-reuse-reverse")
LOOP_ADDS = "stack-loop-adds-768"
SEED_ADDS = "stack-seed43-adds-768"
ADD_ROLES = ("original", "fused")
PLAIN_ADDS = Pair(
    "stack-seed43-plain-adds-768-pair",
    (9939, 9940),
    ADD_ROLES,
    "Fused ordered additions",
    "Training seed 43 · delivery · standard optimizer",
    "stack-seed43-plain-adds-768",
    parent=9662,
)
SOFTMAX = "stack-softmax-768"
SEED_SOFTMAX = Pair(
    "stack-seed43-softmax-768-pair",
    (9705, 9706),
    ADD_ROLES,
    "Strided softmax",
    "Training seed 43 · over ordered additions · batched optimizer",
    "stack-seed43-softmax-768",
    loop=True,
    parent=9662,
)
OPT16 = "stack16-optimizer-768"
SEED_OPT16 = Pair(
    "stack16-seed43-optimizer-768",
    (9702, 9703),
    ("compiled", "batched"),
    "Batch optimizer work",
    "Training seed 43 · background delivery · two hosts",
    ranks=16,
    parent=8529,
)
TPF_SLOT = Pair(
    "tpf-slot-share-768-pair",
    (9691, 9692),
    ("original", "restore"),
    "Share checkpoint storage",
    "60 attention slots · delivery · standard optimizer",
    "tpf-slot-share-768",
)
BIAS_NORM = Pair(
    "bias-norm-mixed-768-pair",
    (9700, 9701),
    ("original", "direct"),
    "Mixed bias normalization",
    "Stock backward · delivery · standard optimizer",
    "bias-norm-mixed-768",
)
TRI = Pair(
    "tpf-tri-768-pair",
    (9714, 9715),
    ("original", "tiles"),
    "Triangle projections",
    "Width 128 · stock backward · delivery · identical builds",
    "tpf-tri-768",
)
SEED_TRI = Pair(
    "tpf-tri-seed43-768-pair",
    (9729, 9730),
    ("original", "tiles"),
    "Triangle projections",
    "Training seed 43 · width 128 · stock backward · both arms built",
    "tpf-tri-seed43-768",
    parent=9662,
)
INDEX_BATCH = Pair(
    "group-index-batch-768-pair",
    (9725, 9726),
    ("control", "indexed"),
    "Batch index checks",
    "Ordered splits and batched checks · delivery · standard optimizer",
    "group-index-batch-768",
)
INDEX16 = INDEX_BATCH._replace(
    timing="group-index-batch-768-2x8-pair",
    jobs=(9888, 9889),
    context="Two hosts · seed 42 · background delivery · standard optimizer",
    panel="group-index-batch-768-2x8",
    ranks=16,
)
ADDS16 = Pair(
    "stack16-adds-768-pair",
    (9955, 9954),
    ADD_ROLES,
    "Fused ordered additions",
    "Two hosts · seed 42 · fused trial first · standard optimizer",
    "stack16-adds-768",
    ranks=16,
)
INDEX_ADDS = Pair(
    "index-adds-768-pair",
    (9980, 9981),
    ADD_ROLES,
    "Fused ordered additions",
    "Batched indexing · background delivery · standard optimizer",
    "index-adds-768",
)
INDEX_OPTIMIZER = Pair(
    "index-optimizer-768-pair",
    (10012, 10013),
    ("compiled", "batched"),
    "Batched optimizer",
    "Batched indexing · fused additions · background delivery",
    "index-optimizer-768",
)
SEED_INDEX_OPTIMIZER = INDEX_OPTIMIZER._replace(
    timing="index-optimizer-seed43-768-pair",
    jobs=(10042, 10041),
    context="Training seed 43 · batched trial first · indexing and fused additions",
    panel="index-optimizer-seed43-768",
    parent=9662,
)
SEED_INDEX16 = INDEX16._replace(
    timing="group-index-batch-768-2x8-seed43-pair",
    jobs=(9893, 9892),
    context="Two hosts · seed 43 · indexed trial first · standard optimizer",
    panel="group-index-batch-768-2x8-seed43",
    parent=8529,
)
REVERSE_INDEX = INDEX_BATCH._replace(
    timing="group-index-batch-768-reverse-pair",
    jobs=(9874, 9873),
    context="Training seed 42 · indexed trial first · standard optimizer",
    panel="group-index-batch-768-reverse",
)
SEED_INDEX = INDEX_BATCH._replace(
    timing="group-index-batch-768-seed43-pair",
    jobs=(9783, 9784),
    context="Training seed 43 · ordered splits and batched checks · standard optimizer",
    panel="group-index-batch-768-seed43",
    parent=9662,
)
DUAL = Pair(
    "tpf-dual-768-pair",
    (9812, 9811),
    ("original", "tiles"),
    "Attention and multiplication",
    "Trial ran first with both cold builds · installed control without custom hooks",
    "tpf-dual-768",
)
SEED_DUAL = DUAL._replace(
    timing="tpf-dual-seed43-768-pair",
    jobs=(9836, 9837),
    context="Training seed 43 · installed control first · only trial paid for builds",
    panel="tpf-dual-seed43-768",
    parent=9662,
)
OVERLAP = DUAL._replace(
    timing="tpf-overlap-768-pair",
    jobs=(10058, 10057),
    name="Attention and multiplication with concurrent compilation",
    context="Training seed 42 · trial first · compiler shared eight CPU cores",
    panel="tpf-overlap-768",
)
SEED_OVERLAP = SEED_DUAL._replace(
    timing="tpf-overlap-seed43-768-pair",
    jobs=(10085, 10086),
    name=OVERLAP.name,
    context="Training seed 43 · installed control first · concurrent trial build",
    panel="tpf-overlap-seed43-768",
)
BLOCK_PAIRS = (
    PLAIN_ADDS,
    TPF_SLOT,
    BIAS_NORM,
    SEED_OPT16,
    TRI,
    SEED_TRI,
    INDEX_BATCH,
    REVERSE_INDEX,
    INDEX16,
    SEED_INDEX16,
    ADDS16,
    INDEX_ADDS,
    INDEX_OPTIMIZER,
    SEED_INDEX_OPTIMIZER,
    SEED_INDEX,
    DUAL,
    SEED_DUAL,
    OVERLAP,
    SEED_OVERLAP,
)
FREEZE = Pair(
    "zip-gc-freeze",
    (9609, 9610),
    GC,
    "Freeze warm objects",
    "Delivery + scheduled GC · control first",
    optional=True,
)
FREEZE_REVERSE = Pair(
    "zip-gc-freeze-reverse",
    (9650, 9649),
    GC,
    "Freeze warm objects",
    "Delivery + scheduled GC · trial first",
    optional=True,
)
FREEZE_PAIRS = (FREEZE, FREEZE_REVERSE)
SEED_FREEZE = Pair(
    "zip-seed43-gc-freeze",
    (9697, 9698),
    GC,
    "Freeze warm objects",
    "Training seed 43 · delivery + scheduled GC · control first",
    parent=9662,
)
JOINT = Pair(
    "stack-joint-768-pair",
    (9573, 9574),
    ("original", "tiles"),
    "Joint attention tiles",
    "Delivery · standard optimizer",
    "stack-joint-768",
    optional=True,
)
# fmt: off
GROUPS = {
    384: (
        Pair("zip-gc-clean", (9483, 9482), GC,
             "Schedule Python GC", "Background delivery · trial first"),
        Pair("zip-gc-clean-forward", (9522, 9523), GC,
             "Schedule Python GC", "Background delivery · control first"),
        Pair("zip-wide-12-suffix-gc", (9527, 9528), RETENTION,
             "Retain final 16 blocks", "Delivery + scheduled GC · control first"),
        Pair("zip-wide-12-suffix-gc-reverse", (9570, 9569), RETENTION,
             "Retain final 16 blocks", "Delivery + scheduled GC · trial first",
             optional=True),
        *FREEZE_PAIRS,
        RETAINED_INDEX,
        Pair("zip16-bounded-receive", (9515, 9516), DELIVERY,
             "Background delivery", "Bounded reader", ranks=16),
    ),
    768: (
        Pair("stack-compile-768-receiver-pair", (9357, 9358), DELIVERY,
             "Background delivery", "Standard optimizer", "stack-receive-768"),
        Pair("stack-loop-768-receiver-pair", (9389, 9390), DELIVERY,
             "Background delivery", "Batched optimizer", "stack-receive-768"),
        Pair("stack-optimizer-768-pair", (9490, 9491), ("compiled", "batched"),
             "Batch optimizer work", "Background delivery", "stack-optimizer-768"),
        Pair("stack-adds-768-pair", (9518, 9519), ADD_ROLES,
             "Fused ordered additions", "Delivery · standard optimizer",
             "stack-adds-768", optional=True),
        Pair("stack-head-768-pair", (9543, 9544), ("original", "direct"),
             "Direct head-major stores", "Delivery · standard optimizer",
             "stack-head-768", optional=True),
        JOINT,
        Pair("stack16-delivery-768", (9551, 9552), DELIVERY,
             "Background delivery", "Standard optimizer", ranks=16, optional=True),
    ),
}
# fmt: on


def require(ok):
    if not ok:
        raise ValueError("Inconsistent scorecard receipt")


def read(path):
    require(not path.is_symlink())
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x))
    return x


def close(x, y):
    require(math.isclose(number(x), number(y), rel_tol=1e-10, abs_tol=1e-12))


def depth_route(spec, crop, record, quality):
    """Both arms use bounded reads and delivery. The trial ran first."""
    fixed = dict(
        crop=384,
        nodes=2,
        per_node=8,
        world_size=16,
        matched_samples=3200,
        reference_job=9516,
        cpu_job=9548,
        decoder_cpu_job=9372,
        zip16_bounded=True,
        zip16_depth_pair=True,
        depth_order=[16, 12],
    )
    if quality:
        fixed.update(
            train_seed=42,
            checkpoint_step=400,
            checkpoints=2,
            evaluations=10,
            targets=4,
            rollouts=5,
        )
        extra = {"quality_job", "seeds", "pairs"}
    else:
        fixed.update(updates=200, timed_updates=180)
        extra = {*DEPTH, "comparison", "same_reference_placement"}
    require(
        crop == 384
        and spec.ranks == 16
        and spec.timing == DEPTH_STEM
        and all(type(j) is int for j in spec.jobs)
        and 9590 < spec.jobs[1] < spec.jobs[0]
        and type(record) is dict
        and record.keys() == fixed.keys() | extra
        and all(type(record[k]) is type(v) and record[k] == v for k, v in fixed.items())
        and all(type(d) is int for d in record["depth_order"])
    )
    if quality:
        return
    # clean_pair requires identical devices within the pair. This separate
    # flag describes the two jobs' placement relative to historical job 9516.
    require(type(record["same_reference_placement"]) is bool)
    comparison = record["comparison"]
    payloads = []
    for role, depth, key in zip(
        DEPTH, (12, 16), ("baseline", "candidate"), strict=True
    ):
        arm = record[role]
        delivery = arm["receiver"]
        power = arm["power"]
        require(
            type(arm["depth"]) is type(comparison[key + "_depth"]) is int
            and arm["depth"] == comparison[key + "_depth"] == depth
            and "hardware" not in arm
            and type(arm["node_telemetry"]) is list
            and len(arm["node_telemetry"]) == 2
            and type(power["intervals"]) is type(power["samples"]) is int
            and power["samples"] - 16 == power["intervals"] > 0
            and type(arm["preclip"]["count"]) is int
            and type(arm["queue_resources"]["samples"]) is int
            and arm["queue_resources"]["samples"] == 128
            and type(delivery) is dict
            and delivery.keys() == {"warmup", "timed"}
            and all(
                type(delivery[w]["deliveries"]) is type(delivery[w]["unpinned"]) is int
                and delivery[w]["deliveries"] == n
                and delivery[w]["unpinned"] > 0
                for w, n in (("warmup", 320), ("timed", 2880))
            )
        )
        payloads.append((delivery["warmup"]["unpinned"], delivery["timed"]["unpinned"]))
        stream = arm["stream"]
        require(
            type(stream) is dict
            and stream.keys() == {"201_400", "221_244", "221_400"}
            and all(
                type(s[k]) is int and s[k] == 0
                for s in stream.values()
                for k in (
                    "native_members",
                    "fallback_members",
                    "native_ns",
                    "fallback_ns",
                )
            )
        )
        close(comparison[key], arm["seconds_per_update"])
        full = number(arm["all_updates_seconds"])
        timed, warm = number(arm["timed_seconds"]), number(arm["warmup_seconds"])
        require(0 < warm < full and timed < full <= timed + warm + 1e-8)
    require(payloads[0] == payloads[1] and sum(payloads[0]) == 1_220_264)
    close(
        comparison["all_updates_saved_s"],
        record["depth12"]["all_updates_seconds"]
        - record["depth16"]["all_updates_seconds"],
    )


def seed_freeze_route(record, quality):
    """Both arms use scheduled GC. Only the trial freezes the warm objects."""
    fixed = dict(
        crop=384,
        world_size=8,
        depth=12,
        train_seed=43,
        parent_job=SEED_FREEZE.parent,
        audit_job=9634,
        cpu_job=9676,
        gc_freeze_384=True,
    )
    if quality:
        fixed.update(
            gc_clean=True,
            gc_schedule=True,
            background_delivery=True,
            checkpoint_step=400,
            checkpoints=2,
            evaluations=10,
            targets=4,
            rollouts=5,
        )
        extra = {"quality_job", "seeds", "pairs"}
    else:
        fixed.update(updates=200, timed_updates=180)
        extra = {*GC, "comparison", "candidate_traffic_per_run"}
    require(record.keys() == fixed.keys() | extra)
    expect({k: record[k] for k in fixed}, fixed)
    if not quality:
        expect(record["comparison"]["matched_samples"], 1600)
        expect(record["comparison"]["lr_updates"], 200)
        for role in GC:
            arm = record[role]
            # Automatic collections also increment the total. freeze_coverage
            # reconstructs it independently from all eight rank schedules.
            counters = arm["gen2"]
            expect(counters["explicit"], 128)
            expect(counters["residual"], 0)
            require(type(counters["total"]) is int and counters["total"] >= 128)
            expect(arm["receiver"]["warmup"]["deliveries"], 160)
            expect(arm["receiver"]["timed"]["deliveries"], 1440)


def block_route(spec, record, quality, root):
    """Use each campaign's own eligibility checks before comparing rates."""
    fixed = dict(crop=768, depth=8, world_size=spec.ranks)
    if spec == SEED_OPT16:
        from scripts.openbind.profiling import stack16_seed_blocks, stack16_seed_quality

        fixed.update(
            stack16_seed_quality._CASE, smoke_job=9695, optimizer_smoke_job=9699
        )
        if not quality:
            audit = stack16_seed_blocks._audit(read(root / "stack16-seed43-audit.json"))
            expect(audit["timed_valid_tokens"], 1623053)
            stack16_seed_blocks._coverage(record, audit)
            expect(record["smoke_job"], fixed["smoke_job"])
            expect(record["optimizer_smoke_job"], fixed["optimizer_smoke_job"])
            return
    elif spec == SEED_INDEX16:
        if not quality:
            from scripts.openbind.profiling import index16_seed_check

            index16_seed_check.validate(record, spec.jobs)
            return
        from scripts.openbind.profiling import stack16_seed_quality

        fixed.update(stack16_seed_quality._CASE, smoke_job=9695, index_smoke_job=9891)
    elif spec in (INDEX_OPTIMIZER, SEED_INDEX_OPTIMIZER):
        from scripts.openbind.profiling import index_optimizer_check

        if not quality:
            if spec == SEED_INDEX_OPTIMIZER:
                from scripts.openbind.profiling import index_optimizer_seed_check

                index_optimizer_seed_check.validate(record, spec.jobs)
            else:
                index_optimizer_check.validate(record, spec.jobs)
            return
        fixed.update(
            reference_job=9310,
            index_smoke_job=9721,
            combined_smoke_job=9968,
            optimizer_smoke_job=index_optimizer_check.pair.JOB,
        )
        if spec == SEED_INDEX_OPTIMIZER:
            fixed.update(
                reference_job=spec.jobs[0],
                dispatch_reference=9310,
                train_seed=43,
                parent_job=9662,
                audit384_job=9634,
                audit_job=9635,
                trial_first=True,
            )
    elif spec == INDEX_ADDS:
        from scripts.openbind.profiling import index_adds_check

        require(spec.roles == ADD_ROLES and spec.ranks == 8 and not spec.loop)
        if not quality:
            index_adds_check.validate(record, spec.jobs)
            return
        fixed.update(
            reference_job=9310,
            smoke_job=9513,
            index_smoke_job=9721,
            combined_smoke_job=index_adds_check.pair.SMOKE_JOB,
        )
    elif spec == ADDS16:
        if not quality:
            from scripts.openbind.profiling import adds16_pair_check

            adds16_pair_check.validate(record, spec.jobs)
            return
        fixed.update(nodes=2, per_node=8, reference_job=9368, additions_smoke_job=9953)
    elif spec == INDEX16:
        if not quality:
            from scripts.openbind.profiling import index16_pair_check

            index16_pair_check.validate(record)
            return
        fixed.update(nodes=2, per_node=8, reference_job=9368, index_smoke_job=9887)
    elif spec == TPF_SLOT:
        fixed.update(reference_job=9310, smoke_job=9675, window_job=9677)
    elif spec == TRI:
        fixed.update(reference_job=9310, smoke_job=9712)
    elif spec in (DUAL, OVERLAP):
        fixed.update(reference_job=9310, smoke_job=9799)
    elif spec in (PLAIN_ADDS, SEED_TRI, SEED_INDEX, SEED_DUAL, SEED_OVERLAP):
        if spec == PLAIN_ADDS and not quality:
            from scripts.openbind.profiling import stack_seed_plain

            stack_seed_plain.validate(record, *spec.jobs)
            return
        fixed.update(
            reference_job=spec.jobs[0],
            dispatch_reference=9310,
            smoke_job={
                PLAIN_ADDS: 9513,
                SEED_TRI: 9712,
                SEED_INDEX: 9721,
                SEED_DUAL: 9799,
                SEED_OVERLAP: 9799,
            }[spec],
            parent_job=9662,
            train_seed=43,
            audit_job=9635,
            audit384_job=9634,
        )
    elif spec in (INDEX_BATCH, REVERSE_INDEX):
        fixed.update(reference_job=9310, smoke_job=9721)
    else:
        fixed.update(reference_job=9310, smoke_job=9696)
        if quality:
            fixed.update(screen_job=9694)
    if quality:
        fixed.update(
            train_seed=fixed.get("train_seed", 42),
            background_delivery=True,
            checkpoint_step=400,
            checkpoints=2,
            evaluations=10,
            targets=4,
            rollouts=5,
        )
        extra = {"quality_job", "seeds", "pairs"}
    else:
        fixed.update(updates=200, timed_updates=180)
        extra = {*spec.roles, "comparison"}
    require(record.keys() == fixed.keys() | extra)
    expect({k: record[k] for k in fixed}, fixed)
    if quality:
        return
    if spec == TRI:
        from scripts.openbind.profiling import tpf_tri_pair

        tpf_tri_pair.validate(record, spec.jobs)
    elif spec == OVERLAP:
        from scripts.openbind.profiling import tpf_overlap_pair

        tpf_overlap_pair.validate(record, spec.jobs)
    elif spec == DUAL:
        from scripts.openbind.profiling import tpf_dual_pair

        tpf_dual_pair.validate(record, spec.jobs)
    elif spec == SEED_DUAL:
        from scripts.openbind.profiling import tpf_dual_seed

        tpf_dual_seed.validate(record, *spec.jobs)
    elif spec == SEED_OVERLAP:
        from scripts.openbind.profiling import tpf_overlap_seed

        tpf_overlap_seed.validate(record, *spec.jobs)
    elif spec == SEED_TRI:
        from scripts.openbind.profiling import tpf_tri_seed

        tpf_tri_seed.validate(record, *spec.jobs)
    elif spec == REVERSE_INDEX:
        from scripts.openbind.profiling import index_batch_reverse

        index_batch_reverse.validate(record, spec.jobs)
    elif spec in (INDEX_BATCH, SEED_INDEX):
        from scripts.openbind.profiling import index_batch_pair

        index_batch_pair.validate(record, spec.jobs, seed43=spec == SEED_INDEX)
    else:
        if spec == TPF_SLOT:
            from scripts.openbind.profiling import tpf_slot_share_quality as gate
        else:
            from scripts.openbind.profiling import bias_norm_pair_quality as gate
        require(gate.qualification(record) == spec.jobs)
    for role in spec.roles:
        arm = record[role]
        require("first_clip_calls" not in arm)
        expect(arm["checkpoint"]["step"], 400)
        expect(arm["checkpoint"]["model_entries"], 4890)
        expect(arm["checkpoint"]["adam_slots"], 4147)
        expect(arm["receiver"]["warmup"]["deliveries"], 160)
        expect(arm["receiver"]["timed"]["deliveries"], 1440)
    if spec == TPF_SLOT:
        # The original arm has no tracker. The restore arm samples memory
        # three times per update on every rank, including the warmup.
        counts = dict(ranks=8, updates=200, rank_updates=1600)
        expect(
            record["original"]["coverage"],
            dict(**counts, restored=0, copy_count=0, storage_rebindings=0),
        )
        trial = record["restore"]["coverage"]
        expect(
            trial,
            dict(
                **counts,
                recycles=2296,
                no_grad=60 * 2296,
                forward=96000,
                restored=96000,
                native=60 * (2296 + 1600),
                released=96000,
                copy_count=0,
                storage_rebindings=288000,
                memory_samples=4800,
                alloc_retries=0,
                ooms=0,
                retained_bytes=60 * 297 * 2**20,
                early_stops=lambda n: type(n) is int and 0 <= n <= 96000,
                min_free_bytes=lambda n: (
                    type(n) is int and 8 * 2**30 <= n <= 81 * 2**30
                ),
                peak_allocated_bytes=lambda n: type(n) is int,
                peak_reserved_bytes=lambda n: type(n) is int,
            ),
        )
        require(
            trial["retained_bytes"]
            <= trial["peak_allocated_bytes"]
            <= trial["peak_reserved_bytes"]
            <= 73 * 2**30
        )


def route(spec, crop, record, *, quality=False, root=ROOT):
    if spec.roles == DEPTH:
        return depth_route(spec, crop, record, quality)
    if spec in BLOCK_PAIRS:
        require(crop == 768)
        return block_route(spec, record, quality, root)
    require(
        record["crop"] == crop
        and record["world_size"] == spec.ranks
        and record["depth"] == (12 if crop == 384 else 8)
        and record.get("nodes", spec.ranks // 8) == spec.ranks // 8
        and record.get("per_node", 8) == 8
    )
    if spec == SEED_FREEZE:
        seed_freeze_route(record, quality)
    elif spec.roles == GC:
        require(record.get("gc_freeze_384", False) is (spec in FREEZE_PAIRS))
        if spec in FREEZE_PAIRS:
            require(record["cpu_job"] == 9330 and crop == 384)
            if quality:
                require(
                    record["gc_clean"] is True
                    and record["gc_schedule"] is True
                    and record["background_delivery"] is True
                )
    if spec.timing == RETAINED_INDEX.timing:
        require(
            crop == 384
            and spec.ranks == 8
            and spec.roles == RETENTION
            and len(spec.jobs) == 2
            and all(type(j) is int for j in spec.jobs)
            and 10056 < spec.jobs[0] < spec.jobs[1]
            and record["cpu_job"] == 9330
            and record["matched_samples"] == 1600
            and record["retained_index_384"] is True
            and record["suffix_smoke_job"] == 9034
            and record["suffix_receiver_384"] is True
            and record["suffix_gc"] is True
            and "suffix_first" not in record
            and not any(k.startswith("reuse_") for k in record)
        )
        if quality:
            require(
                record["retained_blocks"] == 16 and record["index_smoke_job"] == 10056
            )
    elif spec.reuse:
        require(
            crop == 384
            and spec.ranks == 8
            and record["cpu_job"] == 9330
            and record["matched_samples"] == 1600
            and record["reuse_smoke_job"] == 9604
            and record["reuse_gc"] is True
            and record["reuse_receiver_384"] is True
            and record.get("reuse_first", False) is (spec.jobs[0] > spec.jobs[1])
            and not any(k.startswith("suffix_") for k in record)
        )
    elif spec.roles == RETENTION:
        require(
            "retained_index_384" not in record
            and record["suffix_gc"] is True
            and record.get("suffix_first", False) is (spec.jobs[0] > spec.jobs[1])
            and record["suffix_smoke_job"] == 9034
        )
    fields = {}
    if spec.panel == SEED_ADDS or spec == SEED_SOFTMAX:
        require(crop == 768 and spec.ranks == 8 and spec.loop)
        fields = dict(
            train_seed=43,
            parent_job=spec.parent,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=spec.jobs[0],
            smoke_job=9608 if spec.softmax else 9513,
        )
        require(
            all(type(record[k]) is int and record[k] == v for k, v in fields.items())
        )
    elif crop == 768:
        require(record["reference_job"] == (9368 if spec.ranks == 16 else 9310))
    if spec.timing == OPT16:
        require(
            spec.roles == ("compiled", "batched")
            and record["background_delivery"] is True
            and record["optimizer_smoke_job"] == 9622
            and spec.ranks == 16
        )
    if spec.roles == ADD_ROLES or spec == JOINT:
        keys = {"crop", "depth", "world_size", "reference_job", *fields}
        if quality:
            keys.update(
                [
                    "quality_job",
                    "train_seed",
                    "checkpoint_step",
                    "checkpoints",
                    "evaluations",
                    "targets",
                    "rollouts",
                    "seeds",
                    "pairs",
                    "background_delivery",
                ]
            )
        else:
            keys.update(
                [
                    "updates",
                    "timed_updates",
                    "smoke_job",
                    "comparison",
                    *spec.roles,
                ]
            )
        if spec.softmax:
            require(
                record["original_mode"] == "ordered"
                and record["fused_mode"] == "softmax"
                and record["smoke_job"] == 9608
            )
            keys.update(("original_mode", "fused_mode"))
            # Seed 43 records the two modes and the upstream job directly.
            # The earlier seed-42 panel also included a comparison flag.
            if quality and spec.panel == SOFTMAX:
                require(record["stack_softmax_pair"] is True)
                keys.update(("stack_softmax_pair", "smoke_job"))
        if spec.panel == LOOP_ADDS or spec.loop:
            require(record.get("receiver_loop") is True)
            keys.add("receiver_loop")
        require(record.keys() == keys)
        if spec in (JOINT, SEED_SOFTMAX):
            excluded = (
                {"pairs", "seeds", "background_delivery"}
                if quality
                else {"comparison", *spec.roles}
            )
            if spec == SEED_SOFTMAX:
                excluded.update(("receiver_loop", "original_mode", "fused_mode"))
            require(all(type(record[k]) is int for k in keys - excluded))


def loop_adds(root):
    """Bind future job IDs to their verified, optimizer-specific timing pair."""
    path = root / f"{LOOP_ADDS}-pair.json"
    quality = root / f"{LOOP_ADDS}-quality.json"
    if not path.exists() and not path.is_symlink():
        require(not quality.exists() and not quality.is_symlink())
        return None
    receipt = read(path)
    jobs = tuple(receipt[key]["job"] for key in ADD_ROLES)
    require(
        all(type(j) is int and j not in JOINT.jobs for j in jobs)
        and 9572 < jobs[0] < jobs[1]
    )
    spec = Pair(
        LOOP_ADDS + "-pair",
        jobs,
        ADD_ROLES,
        "Fused ordered additions",
        "Delivery · batched optimizer",
        LOOP_ADDS,
    )
    timing(spec, 768, receipt)
    return spec


def seed_parent(root):
    """Bind the eight-rank replay to both CPU schedules and the parent receipt."""
    parent = read(root / "stack-seed43-parent.json")
    pilot = read(root / "stack-seed43-audits.json")
    extra = {
        "parent_job",
        "matched_parent_samples",
        "replay_ranks",
        "parent_recycles_sha256",
        "checkpoint_sha256",
    }
    require(
        not extra.intersection(pilot)
        and parent.keys() == pilot.keys() | extra
        and all(parent[k] == v for k, v in pilot.items())
    )
    expected = dict(
        seed=43,
        ranks=8,
        audit384=9634,
        audit768=9635,
        epochs=2,
        samples_per_epoch=1600,
        matched_across_crops=3200,
        matched_seed_bridge=1600,
        matched_parent_samples=1600,
        replay_ranks=8,
    )
    require(all(type(parent[k]) is int and parent[k] == v for k, v in expected.items()))
    for name in (
        "audit384",
        "audit768",
        "ordered_draws",
        "heights",
        "prefix_heights",
        "recycles",
        "parent_recycles",
        "checkpoint",
    ):
        digest = parent[name + "_sha256"]
        require(
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
        )
    return parent


def seed_freeze(root):
    """Add the seed-43 repetition only after its own CPU and training receipts."""
    path = root / f"{SEED_FREEZE.timing}.json"
    if not path.exists() and not path.is_symlink():
        quality = root / SEED_FREEZE.quality
        require(not quality.exists() and not quality.is_symlink())
        return None
    from scripts.openbind.profiling import (
        stack_seed_audit,
        zip_compare,
        zip_seed_freeze,
    )

    parity = root / Path(zip_seed_freeze.PROOF).name
    require(parity.is_file() and not parity.is_symlink())
    raw = parity.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == zip_seed_freeze.CPU_SHA)
    cpu = zip_seed_freeze.parity.validate(
        json.loads(raw, object_pairs_hook=unique), job=9676
    )
    require(
        stack_seed_audit._hash(seed_parent(root), canonical=True)
        == cpu["seed_receipt_sha256"]
    )
    record = read(path)
    timing(SEED_FREEZE, 384, record)
    expect(record["candidate_traffic_per_run"], zip_compare.counts(cpu["stream"]))
    return SEED_FREEZE


def seed_adds(root):
    """Keep the independent draw order and its parent separate from 9588/9589."""
    path = root / f"{SEED_ADDS}-pair.json"
    if not path.exists() and not path.is_symlink():
        quality = root / f"{SEED_ADDS}-quality.json"
        require(not quality.exists() and not quality.is_symlink())
        return None
    data = read(path)
    jobs = tuple(data[k]["job"] for k in ADD_ROLES)
    parent_id = seed_parent(root)["parent_job"]
    require(
        all(type(j) is int for j in (parent_id, *jobs))
        and 9635 < parent_id < jobs[0] < jobs[1]
    )
    spec = Pair(
        SEED_ADDS + "-pair",
        jobs,
        ADD_ROLES,
        "Fused ordered additions",
        "Training seed 43 · delivery · batched optimizer",
        SEED_ADDS,
        loop=True,
        parent=parent_id,
    )
    timing(spec, 768, data)
    return spec


def depth_pair(root):
    path = root / f"{DEPTH_STEM}.json"
    quality = root / f"{DEPTH_STEM}-quality.json"
    if not path.exists() and not path.is_symlink():
        require(not quality.exists() and not quality.is_symlink())
        return None
    receipt = read(path)
    spec = Pair(
        DEPTH_STEM,
        tuple(receipt[key]["job"] for key in DEPTH),
        DEPTH,
        "Prefetch depth 12 → 16",
        "Bounded reader · delivery · trial first",
        ranks=16,
    )
    timing(spec, 384, receipt)
    return spec


def reuse_pair(root, stem):
    path = root / f"{stem}.json"
    quality = root / f"{stem}-quality.json"
    if not path.exists() and not path.is_symlink():
        require(not quality.exists() and not quality.is_symlink())
        return None
    record = read(path)
    jobs = tuple(record[role]["job"] for role in ("baseline", "candidate"))
    reverse = stem.endswith("-reverse")
    require(
        all(type(j) is int and j > 9604 for j in jobs)
        and jobs[0] != jobs[1]
        and (jobs[0] > jobs[1]) == reverse
    )
    order = "trial first" if reverse else "control first"
    spec = Pair(
        stem,
        jobs,
        ("baseline", "candidate"),
        "Reuse loss calculations",
        f"Delivery + scheduled GC · {order}",
    )
    timing(spec, 384, record)
    return spec


def softmax_pair(root):
    path = root / f"{SOFTMAX}-pair.json"
    if not path.exists() and not path.is_symlink():
        quality = root / f"{SOFTMAX}-quality.json"
        require(not quality.exists() and not quality.is_symlink())
        return None
    record = read(path)
    jobs = tuple(record[k]["job"] for k in ADD_ROLES)
    require(all(type(j) is int for j in jobs) and 9610 < jobs[0] < jobs[1])
    loop = "receiver_loop" in record
    optimizer = "batched" if loop else "standard"
    spec = Pair(
        SOFTMAX + "-pair",
        jobs,
        ADD_ROLES,
        "Strided softmax",
        f"Over ordered additions · {optimizer} optimizer",
        SOFTMAX,
        loop=loop,
    )
    timing(spec, 768, record)
    return spec


def seed_softmax_pair(root):
    """Check the independent parent and the shared 9608 gradient evidence."""
    spec = SEED_SOFTMAX
    path = root / f"{spec.timing}.json"
    if not path.exists() and not path.is_symlink():
        quality = root / spec.quality
        require(not quality.exists() and not quality.is_symlink())
        return None
    from scripts.openbind.profiling import (
        softmax_report,
        stack_seed_audit,
        stack_seed_softmax,
    )

    parent = seed_parent(root)
    smoke = softmax_report.validate(read(root / "bias-softmax-768-upstream.json"), 9608)
    require(
        stack_seed_audit._hash(parent, canonical=True) == stack_seed_softmax.DIGEST
        and stack_seed_audit._hash(smoke["proofs"], canonical=True)
        == stack_seed_softmax.soft.PROOF
    )
    receipt = stack_seed_softmax.validate(read(path), *spec.jobs)
    timing(spec, 768, receipt)
    return spec


def optimizer16_pair(root):
    path = root / f"{OPT16}.json"
    if not path.exists() and not path.is_symlink():
        quality = root / f"{OPT16}-quality.json"
        require(not quality.exists() and not quality.is_symlink())
        return None
    record = read(path)
    roles = ("compiled", "batched")
    jobs = tuple(record[k]["job"] for k in roles)
    require(all(type(j) is int for j in jobs) and 9622 < jobs[0] < jobs[1])
    spec = Pair(
        OPT16,
        jobs,
        roles,
        "Batch optimizer work",
        "Background delivery · two hosts",
        ranks=16,
    )
    timing(spec, 768, record)
    return spec


def groups(root):
    """Use the same timing roles for the scorecard and Slurm accounting."""
    result = GROUPS.copy()
    freeze = seed_freeze(root)
    if freeze:
        specs = result[384]
        index = specs.index(FREEZE_REVERSE) + 1
        result[384] = specs[:index] + (freeze,) + specs[index:]
    depth, combined = depth_pair(root), loop_adds(root)
    if depth:
        result[384] = (*result[384], depth)
    if combined:
        require(not depth or set(depth.jobs).isdisjoint(combined.jobs))
        specs = result[768]
        index = next(i for i, s in enumerate(specs) if s.roles == ADD_ROLES) + 1
        result[768] = specs[:index] + (combined,) + specs[index:]
    for stem in REUSE_PAIRS:
        reuse = reuse_pair(root, stem)
        if reuse:
            require(
                all(
                    set(reuse.jobs).isdisjoint(spec.jobs)
                    for group in result.values()
                    for spec in group
                )
            )
            specs = result[384]
            index = next(i for i, s in enumerate(specs) if s.ranks == 16)
            result[384] = specs[:index] + (reuse,) + specs[index:]
    repeat = seed_adds(root)
    if repeat:
        require(combined is not None)
        specs = result[768]
        index = specs.index(combined) + 1
        result[768] = specs[:index] + (repeat,) + specs[index:]
    for softmax in (softmax_pair(root), seed_softmax_pair(root)):
        if softmax:
            specs = result[768]
            index = specs.index(JOINT)
            result[768] = specs[:index] + (softmax,) + specs[index:]
    optimizer16 = optimizer16_pair(root)
    if optimizer16:
        result[768] = (*result[768], optimizer16)
    for spec in BLOCK_PAIRS:
        path = root / f"{spec.timing}.json"
        if not path.exists() and not path.is_symlink():
            for name in (spec.quality, f"{spec.timing}-blocks.json"):
                require(not (root / name).exists() and not (root / name).is_symlink())
            continue
        timing(spec, 768, read(path), root=root)
        specs = result[768]
        index = (
            len(specs)
            if spec.ranks == 16
            else next(i for i, s in enumerate(specs) if s.ranks == 16)
        )
        result[768] = specs[:index] + (spec,) + specs[index:]
    jobs = [j for group in result.values() for spec in group for j in spec.jobs]
    require(len(jobs) == len(set(jobs)))
    return result


def kernel_coverage(spec, record):
    """Check the first optimizer dispatch and all timed and warmup branches."""
    comparison = record["comparison"]
    counts = dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        matched_replay_ranks=8,
        lr_updates=200,
    )
    smoke = 9608 if spec.softmax else (9571 if spec == JOINT else 9513)
    require(
        record["smoke_job"] == smoke
        and record["updates"] == 200
        and all(
            type(comparison[k]) is int and comparison[k] == n for k, n in counts.items()
        )
    )
    for role in spec.roles:
        arm = record[role]
        if spec == PLAIN_ADDS:
            expect(arm.get("first_clip_calls"), 0)
        elif spec.panel == LOOP_ADDS or spec.loop:
            clip = arm.get("first_clip_calls")
            require(type(clip) is int and clip == 1)
        else:
            require("first_clip_calls" not in arm)
        expected = dict(ranks=8, updates=200, rank_updates=1600)
        if spec == JOINT:
            # All 200 draws per rank, including 287 no-grad recycle passes.
            # The original forward and its checkpoint replay each run once.
            passes = 8 * (287 + 2 * 200)
            expected.update(
                recycles=8 * 287,
                forward=104 * passes,
                backward=104 * 1600,
                stock16_forward=16 * passes,
                stock16_backward=16 * 1600,
                joint_forward=104 * passes if role == "tiles" else 0,
                joint_backward=104 * 1600 if role == "tiles" else 0,
            )
        elif spec.softmax:
            direct = role == "fused"
            expected.update(
                forward=38400,
                recompute=38400,
                ordered=0 if direct else 76800,
                softmax=76800 if direct else 0,
                strided_launches=76800 if direct else 0,
                backwards=38400 if direct else 0,
            )
        else:
            expected.update(
                forward=38400,
                recompute=38400,
                original=0,
                fused=0,
                strided=0,
                contiguous=0,
            )
            expected[role] = 76800
        require(
            arm["receiver"]["warmup"]["deliveries"] == 160
            and arm["checkpoint"]["step"] == 400
            and arm["coverage"] == expected
            and all(type(n) is int for n in arm["coverage"].values())
        )


class Arm(NamedTuple):
    seconds: float
    tokens: int
    rate: float
    p95: float
    allocated: float
    clips: int
    gpu: float
    watts: float
    hits: int
    samples: int


def readings(power, crop, ranks):
    """Count coincident point readings, never adjacent energy intervals."""
    names = ("full_activity", "full_and_90pct")
    stack = ("full_gpu", "full_near_limit")
    fields = names if crop == 384 else stack
    require(power.keys() & set(names + stack) == set(fields))
    full, hits = (power[key] for key in fields)
    samples = power.get("samples")
    require(
        type(samples) is type(full) is type(hits) is int
        and samples > ranks
        and 0 <= hits <= full <= samples
    )
    # The two-host 768 export keeps only the full and joint sample counts.
    if (crop, ranks) != (768, 16) or "intervals" in power:
        intervals = power.get("intervals")
        require(type(intervals) is int and intervals == samples - ranks)
    if (crop, ranks) == (768, 8) or "near_limit" in power:
        near = power.get("near_limit")
        require(type(near) is int and hits <= near <= samples - full + hits)
    return hits, samples


def arm(row, job, ranks, crop):
    require(type(row["job"]) is int and row["job"] == job)
    seconds = number(row["seconds_per_update"])
    require(seconds > 0)
    close(row["timed_seconds"], 180 * seconds)
    # Retention receipts store the rate and gauges together. Recover the
    # integral token count so the two endpoints still have to agree.
    if "hardware" in row:
        power = row["hardware"]
        gauge, rate = power["timed"], number(power["tokens_s"])
        tokens = round(rate * row["timed_seconds"])
    else:
        power, gauge = row["power"], row["telemetry"]
        rate, tokens = number(row["valid_tokens_per_second"]), row["timed_valid_tokens"]
    require(type(tokens) is int and tokens > 0 and number(power["limit_w"]) == 700)
    close(rate * row["timed_seconds"], tokens)
    gpu, watts = number(gauge["gpu"]), number(gauge["watts"])
    p95 = number(row["p95_max_rank_seconds"])
    peak = number(row["peak_allocated_bytes"]) / 2**30
    clips = row["preclip"]["above_threshold"]
    require(
        0 <= gpu <= 100
        and 0 < watts <= 700
        and p95 > 0
        and peak > 0
        and type(clips) is int
        and 0 <= clips <= row["preclip"]["count"] == 200 * ranks
    )
    hits, samples = readings(power, crop, ranks)
    return Arm(seconds, tokens, rate, p95, peak, clips, gpu, watts, hits, samples)


def freeze_coverage(arm, trial):
    """Reconstruct each collector schedule, memory peak and elapsed time."""
    from scripts.openbind.profiling import zip_freeze_rank

    windows = arm["gc_boundaries"]
    require(len(windows) == 8)
    counts = []
    for i, rows in enumerate(windows):
        payload = dict(rank=i, freeze=trial, rows=rows)
        data = zip_freeze_rank.validate(payload, i, trial)
        counts.append(zip_freeze_rank.clean.validate(data, i, True))
    require(arm["gen2"] == {k: sum(c[k] for c in counts) for k in counts[0]})
    summary = arm["gc_wall"]

    def ms(row):
        return (sum(row["collect_ns"]) + row["transition_ns"]) / 1e6

    close(summary["warmup_ms"], fmean(ms(w[0]) for w in windows))
    close(summary["terminal_ms"], fmean(ms(w[-1]) for w in windows))
    close(summary["intermediate_ms"], fmean(ms(r) for w in windows for r in w[1:-1]))
    close(
        summary["timed_ms_per_rank_update"],
        fmean(ms(r) for w in windows for r in w[1:]) * 15 / 180,
    )
    require(
        summary["peak_sampled_rss_bytes"]
        == max(r["rss_bytes"] for w in windows for r in w)
        and summary["peak_rank_rss_growth_bytes"]
        == max(r["rss_bytes"] - w[0]["rss_bytes"] for w in windows for r in w)
    )


def timing(spec, crop, record, *, root=ROOT):
    route(spec, crop, record, root=root)
    comparison = record["comparison"]
    require(
        record.get("updates", 200) == 200
        and record["timed_updates"] == 180
        and record.get("matched_samples", comparison.get("matched_samples"))
        == 200 * spec.ranks
    )
    a, b = (record[key] for key in spec.roles)
    if (spec.roles == ADD_ROLES and spec != ADDS16) or spec == JOINT:
        kernel_coverage(spec, record)
    if spec in FREEZE_PAIRS or spec == SEED_FREEZE:
        freeze_coverage(a, False)
        freeze_coverage(b, True)
    elif spec.roles == GC:
        require((a["gen2"]["explicit"], b["gen2"]["explicit"]) == (16, 128))
    if spec.timing == RETAINED_INDEX.timing:
        for i, row in enumerate((a, b)):
            expect(row["first_index_calls"], 8 * i)
            expect(row["first_batch_checks"], 4 * i)
            require(
                row["retained_blocks"] == 16
                and row["first_batch_attention"] == 418
                and row["first_batch_cueq_attention"] == 344
                and row["first_batch_cueq_multiply"] == 296
                and row["gen2"]["explicit"] == 128
                and row["gen2"]["residual"] == 0
                and row["receiver"]["warmup"]["deliveries"] == 160
            )
    elif spec.reuse:
        for i, row in enumerate((a, b)):
            require(
                row["retained_blocks"] == 0
                and row["gen2"]["explicit"] == 128
                and row["gen2"]["residual"] == 0
                and row["first_batch_attention"] == 434
                and row["first_batch_cueq_attention"] == 376
                and row["first_batch_cueq_multiply"] == 328
                and row["first_batch_preparations"] == i
                and row["preparations"] == 1600 * i
            )
    elif spec.roles == RETENTION:
        require(
            record["suffix_receiver_384"] is True
            and (a["retained_blocks"], b["retained_blocks"]) == (0, 16)
            and all(r["gen2"]["explicit"] == 128 for r in (a, b))
        )
    if crop == 768 and spec.ranks == 16:
        require(
            record["compiled_calls_per_arm"] == 102400
            and record["matched_chunk_heights"] == 3200
            and b["receiver"]["warmup"]["deliveries"] == 320
        )
        if spec.timing == OPT16:
            require(
                record["smoke_job"] == 9367
                and record["parent_job"] == 8433
                and record["audit_job"] == 8432
                and record["schedule_job"] == 9007
                and record["matched_prefix_heights"] == 80
                and record["graphs_per_rank"] == 1
                and type(record["same_reference_placement"]) is bool
                and comparison["matched_replay_ranks"] == 16
                and comparison["lr_updates"] == 200
                and a["receiver"]["warmup"]["deliveries"] == 320
                and all(
                    type(r["first_clip_calls"]) is int and r["first_clip_calls"] == i
                    for i, r in enumerate((a, b))
                )
            )
    if spec.roles == DELIVERY:
        require(
            "receiver" not in a
            and record.get("receiver_loop", False) is (spec.jobs == (9389, 9390))
        )
    for role in (b,) if spec.roles == DELIVERY else (a, b):
        require(role["receiver"]["timed"]["deliveries"] == 180 * spec.ranks)
    x, y = (
        arm(row, job, spec.ranks, crop)
        for row, job in zip((a, b), spec.jobs, strict=True)
    )
    require(x.tokens == y.tokens)
    if spec.timing == RETAINED_INDEX.timing:
        require(x.tokens == 494281)
    ratio = x.seconds / y.seconds
    close(y.rate / x.rate, ratio)
    close(comparison["throughput_pct"], 100 * (ratio - 1))
    close(comparison["seconds_saved_per_update"], x.seconds - y.seconds)
    close(comparison["p95_saved_s"], x.p95 - y.p95)
    if "speedup" in comparison:
        close(comparison["speedup"], ratio)
    else:
        close(comparison["baseline"], x.seconds)
        close(comparison["candidate"], y.seconds)
    return x, y


def panel(spec, crop, record):
    """Bind scores to both training IDs, including multi-pair exports."""
    route(spec, crop, record, quality=True)
    roles = spec.roles
    if spec.timing == RETAINED_INDEX.timing:
        roles = ("control", "index")
    elif spec.reuse:
        roles = ("control", "reuse")
    elif spec.roles == RETENTION:
        roles = ("control", "suffix")
    pairs = record["pairs"]
    seeds = list(range(5))
    independent = spec.panel == SEED_ADDS or spec in (
        PLAIN_ADDS,
        SEED_FREEZE,
        SEED_SOFTMAX,
        SEED_OPT16,
        SEED_TRI,
        SEED_INDEX,
        SEED_INDEX16,
        SEED_INDEX_OPTIMIZER,
        SEED_DUAL,
        SEED_OVERLAP,
    )
    train_seed = 43 if independent else 42
    require(
        type(record["quality_job"]) is int
        and record["quality_job"] > max(spec.jobs)
        and record["train_seed"] == train_seed
        and record["checkpoint_step"] == 400
        and len(pairs) == (2 if spec.panel == "stack-receive-768" else 1)
        and record["seeds"] == seeds
        and all(type(s) is int for s in record["seeds"])
        and record["targets"] == 4
        and record["rollouts"] == 5
        and record["checkpoints"] == 2 * len(pairs)
        and record["evaluations"] == 10 * len(pairs)
    )
    (pair,) = [p for p in pairs if tuple(p[k + "_job"] for k in roles) == spec.jobs]
    if roles == ("control", "suffix"):
        require(record["retained_blocks"] == 16 and pair["suffix_receiver_384"] is True)
    if spec.panel == "stack-receive-768":
        require(pair["receiver_loop"] is (spec.jobs == (9389, 9390)))
    if crop == 768 and spec.roles != DELIVERY:
        require(record["background_delivery"] is True)
    rows = pair["per_seed"]
    if spec.roles in (ADD_ROLES, DEPTH) or spec in (JOINT, SEED_FREEZE, *BLOCK_PAIRS):
        keys = {*roles, "delta"}
        require(
            pair.keys()
            == {"round", "selection", "rmsd", "per_seed"} | {k + "_job" for k in roles}
            and type(pair["round"]) is int
            and pair["round"] == 1
            and pair["selection"].keys() == pair["rmsd"].keys() == keys
            and all(s.keys() == keys | {"seed"} for s in rows)
        )
    require(
        all(type(pair[k + "_job"]) is int for k in roles)
        and [s["seed"] for s in rows] == seeds
        and all(type(s["seed"]) is int for s in rows)
    )
    for row in (pair["selection"], pair["rmsd"], *rows):
        x, y = (number(row[k]) for k in roles)
        require(min(x, y) >= 0 and (row is pair["rmsd"] or max(x, y) <= 1))
        close(row["delta"], y - x)
    for k in (*roles, "delta"):
        close(pair["selection"][k], fmean(s[k] for s in rows))
    return pair["selection"]["delta"], pair["rmsd"]["delta"]


HEAD = (
    "Change and jobs",
    "Seconds / update",
    "Valid tokens / s",
    "P95 change",
    "Peak GiB",
    "GPU % · W / 700\n100% and ≥630 W",
    "Δ selection",
)


def signed(n, precision):
    return f"{n:+.{precision}f}".replace("-", "−")


def allocations(root):
    path = root / ALLOCATIONS
    if not path.exists() and not path.is_symlink():
        return {}
    receipt = read(path)
    require(
        type(receipt) is dict
        and receipt.keys() == {"version", "jobs"}
        and type(receipt["version"]) is int
        and receipt["version"] == 1
        and type(receipt["jobs"]) is list
    )
    by_job = {}
    previous = 0
    for item in receipt["jobs"]:
        require(
            type(item) is dict
            and item.keys() == {"job", "ranks", "elapsed_s"}
            and all(type(n) is int and n > 0 for n in item.values())
            and item["job"] > previous
        )
        previous = item["job"]
        by_job[previous] = item
    return by_job


def allocation_line(spec, record, remaining):
    """Consume both Slurm records together, in control then trial order."""
    if not any(job in remaining for job in spec.jobs):
        return ""
    times = []
    for job, role in zip(spec.jobs, spec.roles, strict=True):
        item = remaining.pop(job, None)
        require(item is not None and item["ranks"] == spec.ranks)
        arm = record[role]
        full = number(arm.get("all_updates_seconds"))
        warm = number(arm.get("warmup_seconds"))
        timed = arm["timed_seconds"]
        elapsed = item["elapsed_s"]
        # Separate rank maxima for warmup and timing can exceed the joint maximum.
        require(0 < warm < full <= elapsed + 1 and timed < full <= warm + timed + 1e-8)
        times.append((elapsed, full))
    (a, x), (b, y) = times
    close(record["comparison"].get("all_updates_saved_s"), x - y)
    gain = signed(100 * (a / b - 1), 2)
    other = signed((b - y) - (a - x), 1)
    first, second = spec.jobs
    return f"""<tr class="allocation" aria-label="Jobs {first} and {second}">
<td colspan="{len(HEAD)}"><div>
<span><b>Slurm</b> {a} → {b} s ({gain}%)</span>
<span><b>200 updates</b> {x:.1f} → {y:.1f} s</span>
<span><b>Other time</b> {other} s</span>
</div></td></tr>"""


def fraction(role, measurement):
    return (
        f'<span><span class="sr">{role} </span>{measurement.hits}'
        '<span aria-hidden="true">/</span><span class="sr"> of </span>'
        f'{measurement.samples}<span class="sr"> readings. </span></span>'
    )


def block_link(spec, root, record):
    path = root / f"{spec.timing}-blocks.json"
    if not path.exists() and not path.is_symlink():
        return ""
    if spec == SEED_OPT16:
        from scripts.openbind.profiling import stack16_seed_blocks

        data = stack16_seed_blocks.verify(
            read(path), record, audit=read(root / "stack16-seed43-audit.json")
        )
    else:
        from scripts.openbind.profiling import paired_blocks

        data = paired_blocks.verify(read(path), record)
    wins = data["faster_blocks"]
    require(type(wins) is int)
    return f'<a href="{path.name}">{wins}/12 faster 15-update blocks</a>'


def row(spec, crop, root, remaining):
    record = read(root / (spec.timing + ".json"))
    a, b = timing(spec, crop, record, root=root)
    line = allocation_line(spec, record, remaining)
    has_blocks = spec in BLOCK_PAIRS or spec.timing == RETAINED_INDEX.timing
    blocks = block_link(spec, root, record) if has_blocks else ""
    gain = 100 * (a.seconds / b.seconds - 1)
    tail = 1000 * (b.p95 - a.p95)
    change = 1000 * (b.seconds - a.seconds)
    speed_class = "gain" if gain > 0 else "cost"
    tail_class = "cost" if tail > 0 else "gain"
    quality = root / spec.quality
    evidence = '<span class="missing">No panel</span>'
    if quality.exists() or quality.is_symlink():
        q = read(quality)
        score, rmsd = panel(spec, crop, q)
        if spec == SEED_OPT16:
            from scripts.openbind.profiling import stack16_seed_quality

            stack16_seed_quality.validate(q, record, q["quality_job"])
        if spec == OVERLAP:
            from scripts.openbind.profiling import tpf_overlap_quality

            tpf_overlap_quality.validate(q, record, q["quality_job"])
        evidence = (
            f"{signed(score, 6)}<small>{signed(rmsd, 5)} RMSD</small>"
            f'<a href="{spec.quality}">Panel {q["quality_job"]}</a>'
        )
    # Expose the jobs to Slurm accounting immediately, but publish these
    # pairs only after both allocation lengths have been reconciled.
    if spec in (SEED_SOFTMAX, *BLOCK_PAIRS) and not line:
        return ""
    cells = (
        f"{a.seconds:.3f} → {b.seconds:.3f}<small>{signed(change, 1)} ms</small>",
        f"{a.rate:.1f} → {b.rate:.1f}"
        f'<strong class="{speed_class}">{signed(gain, 2)}%</strong>',
        f'<b class="{tail_class}">{signed(tail, 0)} ms</b>'
        f"<small>{a.p95:.2f} → {b.p95:.2f} s</small>",
        f"{a.allocated:.2f} → {b.allocated:.2f}"
        f"<small>{a.clips} → {b.clips} clips</small>",
        f"{a.gpu:.1f} → {b.gpu:.1f}%<small>{a.watts:.0f} → {b.watts:.0f} W</small>"
        '<span class="bar" aria-hidden="true">'
        f'<i style="width:{b.watts / 700:.3%}"></i></span>'
        f'<small class="readings">{fraction("Control", a)}'
        f' <span aria-hidden="true">→</span> {fraction("Trial", b)}</small>',
        evidence,
    )
    metrics = "".join(
        f'<td data-label="{k}">{v}</td>' for k, v in zip(HEAD[1:], cells, strict=True)
    )
    tag = '<tr class="with-allocation">' if line else "<tr>"
    return f"""{tag}<th scope="row"><span>{spec.ranks // 8}×8</span> {spec.name}
<small>{spec.context}</small>
<a href="{spec.timing}.json">{spec.jobs[0]} → {spec.jobs[1]}</a>{blocks}</th>
{metrics}</tr>{line}"""


CSS = """
*{box-sizing:border-box}
body{margin:auto;max-width:1320px;padding:28px;color:#163245;background:#f6f9fa;
font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,section{margin-bottom:22px}
h1{margin:4px 0;font-size:clamp(26px,4vw,36px);letter-spacing:-.04em;line-height:1.1}
h2{font-size:20px;margin:0 0 7px}
h2 span{margin-left:12px;font-size:14px;color:#466273;font-weight:500}
p{margin:6px 0}
header>b{color:#096560;letter-spacing:.1em;font-size:13px}
aside{padding:8px 12px;border-left:4px solid #b46414;background:#fff1da;
color:#663802;margin-top:12px}
table{border-collapse:collapse;table-layout:fixed;width:100%;font-size:14px;
background:white}
td,th{border-bottom:1px solid #d8e3e8;text-align:right;padding:9px 10px}
th:first-child{text-align:left}
thead{font-size:13px;color:#425b6d;background:#e7eff2;white-space:pre-line}
thead th:first-child{width:21%}
thead th:nth-child(2),thead th:nth-child(3){width:14%}
thead th:nth-child(4),thead th:nth-child(5),thead th:last-child{width:12%}
tbody th span,.missing{font-size:12px;border-radius:4px;padding:2px 5px;
background:#e2f0ee;color:#135b56}
.missing{background:#eef1f4;color:#4b606e}
small,a,strong{display:block;font-size:13px}
small{font-weight:400;color:#486071}
a{color:#18588b;text-decoration:underline;text-underline-offset:3px;font-weight:500}
a:focus-visible{outline:3px solid #db8328}
.gain{color:#006859}.cost{color:#9a410e}
strong{font-size:17px}
.bar{display:block;width:100%;background:#e0ebee;margin-top:5px}
i{display:block;height:4px;background:#247c83}
.readings{margin-top:3px;font-size:12px}
.readings>span{white-space:nowrap}
.sr{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
footer,.pending{font-size:14px;color:#415b6b}
@media(min-width:1001px) and (max-width:1160px){
table{font-size:13px}small,a,thead{font-size:12px}td,th{padding:8px 5px}
}
@media(max-width:1000px){
body{padding:17px}
table,tbody{display:block;background:transparent}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
background:white;margin-bottom:12px}
tbody th{grid-column:1/-1;white-space:normal;background:#e7eff2}
td{text-align:left}
td:before{content:attr(data-label);display:block;color:#486071;font-size:12px;
font-weight:600;white-space:pre-line}
}
@media(max-width:560px){body{padding:12px}
tbody tr{grid-template-columns:repeat(2,minmax(0,1fr))}
td{padding:8px 6px;font-size:13px}h2 span{display:block;margin-left:0}}
@media(max-width:310px){tbody tr{grid-template-columns:1fr}}
@media print{body{background:white;padding:0}tr{break-inside:avoid}
h2{break-after:avoid}}
"""


ALLOCATION_CSS = """
.with-allocation{margin-bottom:0;break-after:avoid}
.with-allocation>*{border-bottom:0}
.allocation td{grid-column:1/-1;padding:5px 10px;background:#f0f6f7;
font-size:13px;color:#345567;text-align:left}
.allocation div{display:flex;flex-wrap:wrap;gap:3px 28px}
footer a{display:inline;font-size:inherit}
"""


def report(root=ROOT):
    sections, pending = [], []
    remaining = allocations(root)
    styles, note = "", ""
    if remaining:
        styles = ALLOCATION_CSS
        note = f"""<p><a href="{ALLOCATIONS}">Slurm elapsed time</a> (±1 s)
includes runtime staging and postchecks. Queue time is excluded.
Slurm gain is control elapsed time divided by trial time minus one.
The 200 updates include 20 warmups. Other time shows the change in
elapsed time outside those updates.</p>
"""
    if (root / "power-repeat.html").is_file():
        note += (
            '<p><a href="power-repeat.html">Compare activity, power and clocks '
            "on the same H100s</a> across six 768-token runs.</p>"
        )
    columns = "".join(f'<th scope="col">{k}</th>' for k in HEAD)
    for crop, specs in groups(root).items():
        rows = []
        depth = "12" if crop == 384 else "8"
        if any(s.roles == DEPTH for s in specs):
            depth = "12 except for the 12 → 16 comparison"
        for spec in specs:
            path = root / (spec.timing + ".json")
            if spec.optional and not path.exists() and not path.is_symlink():
                if spec == JOINT or spec in FREEZE_PAIRS:
                    panel_path = root / spec.quality
                    require(not panel_path.exists() and not panel_path.is_symlink())
                pending.append(f"{spec.name} ({spec.jobs[0]} → {spec.jobs[1]})")
                continue
            if rendered := row(spec, crop, root, remaining):
                rows.append(rendered)
        sections.append(f"""<section><h2 id="t{crop}">{crop} tokens
<span>Prefetch depth {depth}</span></h2>
<table aria-labelledby="t{crop}"><thead><tr>{columns}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></section>""")
    require(not remaining)
    missing = (
        f'<p class="pending">Timing unavailable · {" · ".join(pending)}</p>'
        if pending
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenFold3 · H100 training scorecard</title><style>{CSS}{styles}</style></head>
<body><main><header><b>OPENFOLD3 · H100</b><h1>Matched training runs</h1>
<p>Control → trial · Hosts × GPUs per host · 180 timed updates after 20 warmups</p>
<aside><b>Each throughput gain uses its own paired control.</b>
Never multiply percentages across jobs.</aside></header>
{"".join(sections)}{missing}
<footer><p>Changes are trial minus control. Lower times are better.
<b>P95</b> uses each update’s slowest rank. Peak GiB measures allocated GPU memory.
Clips count preclip norms above 10 over all 200 updates.</p>
<p><b>GPU activity</b> measures time with kernels running. It cannot measure
Tensor Core utilization. Watts are mean board readings. Bars show trial power
against the 700 W limit. Fractions count readings with both 100% activity and
≥630 W on the same GPU, out of all timed readings across GPUs.
These samples cannot establish sustained use or useful throughput.</p>
<p>Higher <b>weighted selection</b> and lower RMSD are better.
Five evaluation seeds reuse each step-400 checkpoint on four targets.
Small changes can reflect training variation. Links open the numeric receipts.</p>
{note}</footer>
</main></body></html>"""


if __name__ == "__main__":
    try:
        print(report())
    except (KeyError, TypeError, ValueError, OSError, ArithmeticError):
        sys.exit("Missing or inconsistent H100 scorecard receipts")
