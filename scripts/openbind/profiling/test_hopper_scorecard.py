"""Check the offline receipts and rehearse optional two-host and kernel pairs."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.openbind.profiling import hopper_scorecard as card


def archive(spec):
    return card.read(card.ROOT / f"{spec.timing}.json")


def write(path, value):
    path.write_text(json.dumps(value))


def combined_timing():
    timing = dict(archive(card.GROUPS[768][3]), receiver_loop=True)
    timing["original"].update(job=9601, first_clip_calls=1)
    timing["fused"].update(job=9603, first_clip_calls=1)
    return timing


def joint_timing():
    timing = dict(archive(card.GROUPS[768][3]), smoke_job=9571)
    timing["tiles"] = timing.pop("fused")
    for role, job in (("original", 9573), ("tiles", 9574)):
        timing[role].update(
            job=job,
            coverage=dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                recycles=2296,
                forward=571584,
                backward=166400,
                stock16_forward=87936,
                stock16_backward=25600,
                joint_forward=571584 if role == "tiles" else 0,
                joint_backward=166400 if role == "tiles" else 0,
            ),
        )
    return timing


def _kernel_quality(trial, first, second, quality_job):
    record = card.read(card.ROOT / "stack-optimizer-768-quality.json")
    record.update(quality_job=quality_job)
    (pair,) = record["pairs"]
    for old, role, job in (("compiled", "original", first), ("batched", trial, second)):
        del pair[old + "_job"]
        pair[role + "_job"] = job
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row[role] = row.pop(old)
    return record


def combined_quality():
    return dict(_kernel_quality("fused", 9601, 9603, 9604), receiver_loop=True)


def joint_quality():
    return _kernel_quality("tiles", 9573, 9574, 9606)


def freeze_receipts(spec=card.FREEZE):
    from scripts.openbind.profiling.test_zip_freeze_rank import example

    source = card.GROUPS[384][1]
    record = dict(archive(source), gc_freeze_384=True)
    panel = dict(
        card.read(card.ROOT / source.quality),
        gc_freeze_384=True,
        quality_job=max(spec.jobs) + 10,
    )
    for i, key in enumerate(card.GC):
        arm = record[key]
        arm.update(
            job=spec.jobs[i],
            gen2=dict(explicit=128, total=128, residual=0),
            gc_boundaries=[example(rank, bool(i))["rows"] for rank in range(8)],
            gc_wall=dict(
                warmup_ms=0.001 + 0.0001 * i,
                intermediate_ms=0.001,
                terminal_ms=0.002 + 0.0001 * i,
                timed_ms_per_rank_update=(0.016 + 0.0001 * i) / 180,
                peak_sampled_rss_bytes=2**30,
                peak_rank_rss_growth_bytes=0,
            ),
        )
        panel["pairs"][0][key + "_job"] = arm["job"]
    return record, panel


def seed_freeze_receipts(root):
    from scripts.openbind.profiling import zip_compare

    parity = "zip-seed43-wide-12-parity.json"
    for name in (parity, "stack-seed43-parent.json", "stack-seed43-audits.json"):
        (root / name).write_bytes((card.ROOT / name).read_bytes())
    timing, panel = freeze_receipts(card.SEED_FREEZE)
    for row in (timing, panel):
        row.update(train_seed=43, parent_job=9662, audit_job=9634, cpu_job=9676)
    timing["candidate_traffic_per_run"] = zip_compare.counts(
        card.read(root / parity)["stream"]
    )
    return timing, panel


def softmax_receipts(loop):
    modes = dict(smoke_job=9608, original_mode="ordered", fused_mode="softmax")
    if loop:
        modes["receiver_loop"] = True
    timing = archive(card.GROUPS[768][3]) | modes
    quality = (
        dict(_kernel_quality("fused", 9612, 9614, 9617), stack_softmax_pair=True)
        | modes
    )
    for role, job in zip(card.ADD_ROLES, (9612, 9614), strict=True):
        direct = role == "fused"
        arm = timing[role]
        if loop:
            arm["first_clip_calls"] = 1
        arm.update(
            job=job,
            coverage=dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                forward=38400,
                recompute=38400,
                ordered=0 if direct else 76800,
                softmax=76800 if direct else 0,
                strided_launches=76800 if direct else 0,
                backwards=38400 if direct else 0,
            ),
        )
    return timing, quality


def seed_softmax_receipts(root):
    for name in (
        "stack-seed43-parent.json",
        "stack-seed43-audits.json",
        "bias-softmax-768-upstream.json",
    ):
        (root / name).write_bytes((card.ROOT / name).read_bytes())
    timing, quality = softmax_receipts(True)
    del quality["stack_softmax_pair"]
    quality["quality_job"] = 9714
    for record in (timing, quality):
        record.update(
            train_seed=43,
            parent_job=9662,
            audit384_job=9634,
            audit_job=9635,
            reference_job=9705,
            dispatch_reference=9310,
        )
    jobs = []
    for role, job in zip(card.ADD_ROLES, (9705, 9706), strict=True):
        timing[role]["job"] = job
        quality["pairs"][0][role + "_job"] = job
        elapsed = int(timing[role]["all_updates_seconds"]) + 100
        jobs.append(dict(job=job, ranks=8, elapsed_s=elapsed))
    return timing, quality, dict(version=1, jobs=jobs)


def index16_receipts(spec=card.INDEX16):
    """Synthetic coverage built from the earlier 16-rank receipt shape."""
    independent = spec == card.SEED_INDEX16
    src = card.SEED_OPT16.timing if independent else card.OPT16
    timing = card.read(card.ROOT / f"{src}.json")
    quality = card.read(card.ROOT / f"{src}-quality.json")
    for data in (timing, quality):
        del data["optimizer_smoke_job"]
        data["index_smoke_job"] = 9891 if independent else 9887
    quality["quality_job"] = 9900
    (panel,) = quality["pairs"]
    for i, (old, new) in enumerate(
        zip(("compiled", "batched"), spec.roles, strict=True)
    ):
        arm = timing.pop(old)
        del arm["first_clip_calls"]
        arm.update(job=spec.jobs[i], first_index_calls=(6 if independent else 20) * i)
        if independent:
            arm.update(
                first_index_completed=1,
                first_index_groups=3,
                first_index_splits=6,
                first_batch_checks=3 * i,
            )
        timing[new] = arm
        del panel[old + "_job"]
        panel[new + "_job"] = spec.jobs[i]
        for row in (panel["selection"], panel["rmsd"], *panel["per_seed"]):
            row[new] = row.pop(old)
    return timing, quality


def block_pair_receipts(root, spec):
    if spec == card.OVERLAP:
        return archive(spec), card.read(card.ROOT / spec.quality)
    if spec == card.SEED_INDEX_OPTIMIZER:
        from scripts.openbind.profiling.test_index_optimizer_seed_check import fixture

        timing, _ = fixture()
        timing["reference_job"] = spec.jobs[0]
        _, quality = block_pair_receipts(root, card.INDEX_OPTIMIZER)
        quality.update(
            train_seed=43,
            parent_job=9662,
            audit_job=9635,
            audit384_job=9634,
            dispatch_reference=9310,
            reference_job=spec.jobs[0],
            trial_first=True,
            quality_job=max(spec.jobs) + 1,
        )
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            timing[role]["job"] = job
            quality["pairs"][0][role + "_job"] = job
        return timing, quality
    if spec == card.INDEX_OPTIMIZER:
        from scripts.openbind.profiling.test_index_optimizer_check import fixture

        quality = card.read(card.ROOT / "stack-optimizer-768-quality.json")
        quality.update(
            index_smoke_job=9721,
            combined_smoke_job=9968,
            optimizer_smoke_job=10011,
            quality_job=spec.jobs[1] + 2,
        )
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            quality["pairs"][0][role + "_job"] = job
        return fixture(spec.jobs)[0], quality
    if spec == card.INDEX_ADDS:
        from scripts.openbind.profiling.test_index_adds_check import fixture

        quality = card.read(card.ROOT / "stack-adds-768-quality.json")
        quality.update(
            smoke_job=9513,
            index_smoke_job=9721,
            combined_smoke_job=9968,
            quality_job=spec.jobs[1] + 2,
        )
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            quality["pairs"][0][role + "_job"] = job
        return fixture(spec.jobs)[0], quality
    if spec == card.ADDS16:
        from scripts.openbind.profiling.test_adds16_pair_check import fixture

        _, quality = index16_receipts(spec)
        del quality["index_smoke_job"]
        quality.update(additions_smoke_job=9953, quality_job=max(spec.jobs) + 2)
        return fixture(spec.jobs)[0], quality
    if spec == card.PLAIN_ADDS:
        from scripts.openbind.profiling.test_stack_seed_plain import fixture

        timing, _ = fixture(spec.jobs)
        quality = card.read(card.ROOT / (card.SEED_ADDS + "-quality.json"))
        del quality["receiver_loop"]
        quality.update(reference_job=spec.jobs[0], quality_job=spec.jobs[1] + 2)
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            quality["pairs"][0][role + "_job"] = job
        return timing, quality
    if spec in (card.INDEX16, card.SEED_INDEX16):
        return index16_receipts(spec)
    if spec == card.SEED_OPT16:
        return seed_optimizer_receipts(root)
    timing = archive(card.GROUPS[768][4])
    quality = _kernel_quality(spec.roles[1], *spec.jobs, max(spec.jobs) + 20)
    counts = dict(ranks=8, updates=200, rank_updates=1600)
    if spec in (card.SEED_DUAL, card.SEED_OVERLAP):
        from scripts.openbind.profiling.test_tpf_dual_seed import fixture

        timing = fixture()
        timing["reference_job"] = spec.jobs[0]
        quality.update(
            train_seed=43,
            parent_job=9662,
            audit_job=9635,
            audit384_job=9634,
            reference_job=spec.jobs[0],
            dispatch_reference=9310,
            smoke_job=9799,
        )
    elif spec == card.SEED_TRI:
        from scripts.openbind.profiling.test_tpf_tri_seed import fixture

        timing = fixture()
        quality.update(
            train_seed=43,
            parent_job=9662,
            audit_job=9635,
            audit384_job=9634,
            reference_job=9729,
            dispatch_reference=9310,
            smoke_job=9712,
        )
    elif spec in (card.INDEX_BATCH, card.REVERSE_INDEX, card.SEED_INDEX):
        timing = card.read(card.ROOT / "group-index-768-pair.json")
        timing.update(smoke_job=9721)
        timing["control"]["first_batch_checks"] = 0
        timing["indexed"]["first_batch_checks"] = 4
        quality.update(smoke_job=9721)
        if spec == card.SEED_INDEX:
            for record in (timing, quality):
                record.update(
                    train_seed=43,
                    parent_job=9662,
                    audit384_job=9634,
                    audit_job=9635,
                    dispatch_reference=9310,
                    reference_job=spec.jobs[0],
                )
            for i, role in enumerate(spec.roles):
                row = timing[role]
                row.update(
                    first_index_calls=24 * i,
                    first_batch_checks=12 * i,
                    first_index_groups=12,
                    first_index_completed=1,
                    first_index_splits=24,
                    timed_valid_tokens=820614,
                    valid_tokens_per_second=820614 / row["timed_seconds"],
                )
        (pair,) = quality["pairs"]
        pair["control_job"] = pair.pop("original_job")
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row["control"] = row.pop("original")
    elif spec == card.DUAL:
        from scripts.openbind.profiling import tpf_dual_pair

        timing = joint_timing()
        timing.update(smoke_job=9799)
        quality.update(smoke_job=9799)
        timing["original"]["coverage"] = dict(**counts, custom_build=0, custom_hooks=0)
        timing["tiles"]["coverage"] = dict(**counts, **tpf_dual_pair.counts(200, 287))
    elif spec == card.TRI:
        from scripts.openbind.profiling.tpf_tri_quality import dispatch_counts

        timing = joint_timing()
        timing.update(smoke_job=9712)
        quality.update(smoke_job=9712)
        for role in spec.roles:
            timing[role]["coverage"] = dict(**counts, **dispatch_counts(200, 287, role))
    elif spec == card.TPF_SLOT:
        timing.update(smoke_job=9675, window_job=9677)
        quality.update(smoke_job=9675, window_job=9677)
        timing["restore"] = timing.pop("direct")
        timing["original"]["coverage"] = dict(
            **counts, restored=0, copy_count=0, storage_rebindings=0
        )
        timing["restore"]["coverage"] = dict(
            **counts,
            recycles=2296,
            no_grad=137760,
            forward=96000,
            restored=96000,
            copy_count=0,
            storage_rebindings=288000,
            native=233760,
            released=96000,
            memory_samples=4800,
            alloc_retries=0,
            ooms=0,
            early_stops=48000,
            min_free_bytes=10 * 2**30,
            retained_bytes=18685624320,
            peak_allocated_bytes=60 * 2**30,
            peak_reserved_bytes=63 * 2**30,
        )
    else:
        timing.update(smoke_job=9696)
        quality.update(screen_job=9694, smoke_job=9696)
        for role in spec.roles:
            timing[role]["coverage"] = dict(
                **counts,
                recycles=2296,
                no_grad=110208,
                forward=76800,
                recompute=76800,
                backward=76800,
                original=263808 if role == "original" else 0,
                direct=263808 if role == "direct" else 0,
            )
    for role, job in zip(spec.roles, spec.jobs, strict=True):
        timing[role]["job"] = job
    return timing, quality


def seed_optimizer_receipts(root):
    audit = "stack16-seed43-audit.json"
    (root / audit).write_bytes((card.ROOT / audit).read_bytes())
    timing = card.read(card.ROOT / f"{card.OPT16}.json")
    quality = card.read(card.ROOT / f"{card.OPT16}-quality.json")
    for data in timing, quality:
        del data["reference_job"]
        data.update(
            train_seed=43,
            parent_job=8529,
            audit384_job=8502,
            audit_job=9673,
            schedule_job=9130,
            smoke_job=9695,
            optimizer_smoke_job=9699,
        )
    del timing["same_reference_placement"]
    timing["same_pair_placement"] = True
    quality["quality_job"] = 9723
    for role, job in zip(("compiled", "batched"), (9702, 9703), strict=True):
        arm = timing[role]
        rate = 1623053 / arm["timed_seconds"]
        arm.update(
            job=job,
            timed_valid_tokens=1623053,
            valid_tokens_per_second=rate,
            valid_tokens_per_second_per_gpu=rate / 16,
        )
        quality["pairs"][0][role + "_job"] = job
    return timing, quality


def block_receipt(spec, timing):
    from scripts.openbind.profiling import paired_blocks, stack16_seed_blocks

    means = [timing[k]["seconds_per_update"] for k in spec.roles]
    rows = [[[15 * mean] * spec.ranks for _ in range(12)] for mean in means]
    if spec == card.SEED_OPT16:
        identity, _ = stack16_seed_blocks._coverage(
            timing, card.read(card.ROOT / "stack16-seed43-audit.json")
        )
    else:
        identity = dict(crop=timing["crop"], jobs=list(spec.jobs))
        if spec in (card.PLAIN_ADDS, card.SEED_INDEX_OPTIMIZER):
            identity.update(train_seed=43, parent_job=9662, audit_job=9635)
        elif spec in (
            card.SEED_TRI,
            card.SEED_INDEX,
            card.SEED_DUAL,
            card.SEED_OVERLAP,
        ):
            identity.update(train_seed=43, parent_job=9662)
        elif spec == card.SEED_INDEX16:
            identity.update(train_seed=43, parent_job=8529, audit_job=9673)
    return dict(
        **identity,
        rank_seconds=rows,
        **paired_blocks.summarize(rows, means, world=spec.ranks),
    )


def stack16():
    # Use the 9368 telemetry layout returned by stack16.clean for both arms.
    clean = card.read(card.ROOT / "stack-compile-768-2x8-clean.json")
    side = dict(clean, preclip=dict(count=3200, above_threshold=3))
    seconds = clean["seconds_per_update"]
    return dict(
        crop=768,
        depth=8,
        world_size=16,
        nodes=2,
        per_node=8,
        reference_job=clean["job"],
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        compiled_calls_per_arm=clean["compiled_calls"],
        matched_chunk_heights=3200,
        sync=dict(side, job=9551),
        receive=dict(
            side,
            job=9552,
            receiver=dict(warmup=dict(deliveries=320), timed=dict(deliveries=2880)),
        ),
        comparison=dict(
            baseline=seconds,
            candidate=seconds,
            seconds_saved_per_update=0,
            all_updates_saved_s=0,
            throughput_pct=0,
            p95_saved_s=0,
        ),
    )


def reverse():
    regular = card.GROUPS[384][2]
    timing = dict(archive(regular), suffix_first=True)
    timing["baseline"]["job"] = 9570
    timing["candidate"]["job"] = 9569
    q = card.read(card.ROOT / regular.quality)
    q.update(quality_job=9600, suffix_first=True)
    q["pairs"][0].update(control_job=9570, suffix_job=9569)
    return timing, q


def reuse_receipts(reverse):
    spec = card.GROUPS[384][2]
    timing = archive(spec)
    quality = card.read(card.ROOT / spec.quality)
    for d in timing, quality:
        for key in tuple(d):
            if key.startswith("suffix_"):
                del d[key]
        d.update(
            matched_samples=1600,
            reuse_gc=True,
            reuse_receiver_384=True,
            reuse_smoke_job=9604,
        )
        if reverse:
            d["reuse_first"] = True
    quality.pop("retained_blocks")
    quality.update(quality_job=9830)
    (pair,) = quality["pairs"]
    del pair["suffix_receiver_384"], pair["suffix_job"]
    for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
        row["reuse"] = row.pop("suffix")
    for i, role in enumerate(("baseline", "candidate")):
        job = (9821 - i) if reverse else (9810 + i)
        pair[("control", "reuse")[i] + "_job"] = job
        timing[role].update(
            job=job,
            retained_blocks=0,
            first_batch_attention=434,
            first_batch_cueq_attention=376,
            first_batch_cueq_multiply=328,
            first_batch_preparations=i,
            preparations=i * 1600,
        )
    return timing, quality


def depth_receipts():
    """Recast the 2×8 archive to rehearse the two delivered arms offline."""
    source = card.GROUPS[384][-1]
    timing = archive(source)
    quality = card.read(card.ROOT / source.quality)
    for row in (timing, quality):
        row.pop("depth")
        row.update(
            nodes=2,
            per_node=8,
            matched_samples=3200,
            reference_job=9516,
            cpu_job=9548,
            decoder_cpu_job=9372,
            zip16_depth_pair=True,
            depth_order=[16, 12],
        )
    timing.pop("reference_jobs")
    timing["same_reference_placement"] = False
    timing["comparison"].update(baseline_depth=12, candidate_depth=16)
    quality["quality_job"] = 9635
    (pair,) = quality["pairs"]
    for depth, role, job in ((12, "sync", 9634), (16, "receive", 9632)):
        key = f"depth{depth}"
        arm = timing[key] = timing.pop(role)
        arm.update(job=job, depth=depth, queue_resources=dict(samples=128))
        if depth == 12:
            arm["receiver"] = archive(source)["receive"]["receiver"]
        del pair[role + "_job"]
        pair[key + "_job"] = job
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row[key] = row.pop(role)
    return timing, quality


def required_timings(root):
    for group in card.GROUPS.values():
        for spec in group:
            if not spec.optional:
                write(root / (spec.timing + ".json"), archive(spec))
    return root


class Scorecard(unittest.TestCase):
    def receipts(self):
        return required_timings(Path(self.enterContext(tempfile.TemporaryDirectory())))

    def test_scoped_collections(self):
        root = self.receipts()
        data, panel = freeze_receipts()
        path = root / (card.FREEZE.timing + ".json")
        write(root / card.FREEZE.quality, panel)
        with self.assertRaises(ValueError):
            card.report(root)
        write(path, data)
        self.assertIn("9609 → 9610", card.report(root))
        write(root / card.FREEZE.quality, panel | {"gc_freeze_384": False})
        with self.assertRaises(ValueError):
            card.report(root)
        for key in ("before", "transition_ns", "collect_ns"):
            data, _ = freeze_receipts()
            data["scheduled"]["gc_boundaries"][0][-1][key] = (
                [1000] if key == "collect_ns" else 0
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                card.timing(card.FREEZE, 384, data)

    def test_freeze_trial_first(self):
        spec = card.FREEZE_REVERSE
        data, panel = freeze_receipts(spec)
        card.timing(spec, 384, data)
        card.panel(spec, 384, panel)
        with self.assertRaises(ValueError):
            card.panel(card.FREEZE, 384, panel)
        data["scheduled"]["gen2"]["explicit"] -= 1
        with self.assertRaises(ValueError):
            card.timing(spec, 384, data)
        data, _ = freeze_receipts(spec)
        data["scheduled"], data["control"] = data["control"], data["scheduled"]
        with self.assertRaises(ValueError):
            card.timing(spec, 384, data)

    def test_independently_count_automatic_collections(self):
        spec = card.SEED_FREEZE
        if not (card.ROOT / (spec.timing + ".json")).is_file():
            self.skipTest("No independent freeze result")
        data = card.read(card.ROOT / (spec.timing + ".json"))
        card.timing(spec, 384, data)
        counts = data["scheduled"]["gen2"]
        self.assertEqual(counts, dict(explicit=128, total=576, residual=0))
        counts["total"] = counts["explicit"]
        with self.assertRaises(ValueError):
            card.timing(spec, 384, data)

    def test_seed_freeze_when_available(self):
        from scripts.openbind.profiling import scorecard_allocations

        spec = card.SEED_FREEZE
        root = self.receipts()
        original = card.report(root)
        timing, panel = seed_freeze_receipts(root)
        self.assertEqual(card.report(root), original)
        self.assertNotIn("9697 → 9698", original)
        quality = root / spec.quality
        write(quality, panel)
        with self.assertRaises(ValueError):
            card.report(root)
        quality.unlink()
        write(root / (spec.timing + ".json"), timing)
        page = card.report(root)
        self.assertIn("9697 → 9698", page)
        self.assertIn("Training seed 43 · delivery + scheduled GC", page)
        self.assertEqual(page.count("No panel"), original.count("No panel") + 1)
        self.assertNotIn(spec.quality, page)
        allocated = scorecard_allocations.expected(root)
        for job in spec.jobs:
            self.assertEqual(allocated[job][:2], ((9697, 9698), 8))
        write(quality, panel)
        write(root / (card.FREEZE.timing + ".json"), archive(card.FREEZE))
        page = card.report(root)
        self.assertIn("9609 → 9610", page)
        self.assertEqual(page.count("9697 → 9698"), 1)
        self.assertIn(f'href="{spec.quality}">Panel {panel["quality_job"]}', page)

    def test_seed_freeze_evidence(self):
        spec = card.SEED_FREEZE
        root = self.receipts()
        timing, panel = seed_freeze_receipts(root)
        path = root / (spec.timing + ".json")
        write(path, timing)
        for name, bad in (
            ("stack-seed43-parent", dict(checkpoint_sha256="f" * 64)),
            ("stack-seed43-audits", dict(audit384=8047)),
            ("zip-seed43-wide-12-parity", dict(different_batches=1)),
        ):
            with self.subTest(file=name):
                proof = root / (name + ".json")
                write(proof, card.read(proof) | bad)
                with self.assertRaises(ValueError):
                    card.groups(root)
                proof.write_bytes((card.ROOT / proof.name).read_bytes())
        for row, changes in (
            (timing, dict(train_seed=42)),
            (timing, dict(parent_job=8051)),
            (timing, dict(audit_job=9635)),
            (timing, dict(cpu_job=9330)),
            (timing, dict(gc_freeze_384=1)),
            (timing, dict(depth=8)),
            (timing["control"], dict(job=9698)),
            (timing["comparison"], dict(lr_updates=199)),
            (timing["comparison"], dict(matched_samples=1599)),
            (timing["scheduled"]["receiver"]["warmup"], dict(deliveries=159)),
            (timing["scheduled"]["gc_boundaries"][7][-1], dict(transition_ns=0)),
            (timing["control"]["gen2"], dict(residual=1)),
            (timing["scheduled"]["gen2"], dict(total=576)),
            (timing["candidate_traffic_per_run"]["221_400"], dict(native_members=1)),
        ):
            with self.subTest(changes=changes), mock.patch.dict(row, changes):
                write(path, timing)
                with self.assertRaises(ValueError):
                    card.groups(root)
        (pair,) = panel["pairs"]
        for row, changes in (
            (panel, dict(train_seed=42)),
            (panel, dict(parent_job=8051)),
            (panel, dict(audit_job=8047)),
            (panel, dict(cpu_job=9330)),
            (panel, dict(quality_job=9698)),
            (panel, dict(gc_schedule=False)),
            (panel, dict(background_delivery=1)),
            (pair, dict(control_job=9609, scheduled_job=9610)),
            (pair, dict(control_job=9698, scheduled_job=9697)),
            (pair, dict(round=2)),
            (pair["per_seed"][0], dict(delta=1.0)),
        ):
            with (
                self.subTest(changes=changes),
                mock.patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                card.panel(spec, 384, panel)

    def test_batched_on_sixteen(self):
        root = self.receipts()
        timing = stack16()
        timing.update(
            smoke_job=9367,
            optimizer_smoke_job=9622,
            parent_job=8433,
            audit_job=8432,
            schedule_job=9007,
            matched_prefix_heights=80,
            graphs_per_rank=1,
            background_delivery=True,
            same_reference_placement=False,
        )
        timing["comparison"].update(lr_updates=200, matched_replay_ranks=16)
        timing["compiled"] = dict(
            timing.pop("sync"),
            job=9632,
            first_clip_calls=0,
            receiver=timing["receive"]["receiver"],
        )
        timing["batched"] = dict(timing.pop("receive"), job=9633, first_clip_calls=1)
        path = root / (card.OPT16 + ".json")
        quality = root / (card.OPT16 + "-quality.json")
        panel = card.read(card.ROOT / "stack-optimizer-768-quality.json")
        panel.update(
            quality_job=9634,
            optimizer_smoke_job=9622,
            reference_job=9368,
            world_size=16,
            nodes=2,
            per_node=8,
        )
        panel["pairs"][0].update(compiled_job=9632, batched_job=9633)
        write(quality, panel)
        with self.assertRaises(ValueError):
            card.report(root)
        write(path, timing)
        self.assertIn("9632 → 9633", card.report(root))
        for change in (
            dict(optimizer_smoke_job=9367),
            dict(parent_job=8051),
            dict(background_delivery=False),
            dict(graphs_per_rank=2),
        ):
            write(path, timing | change)
            with self.assertRaises(ValueError):
                card.report(root)
        write(path, timing)
        write(quality, panel | dict(optimizer_smoke_job=9367))
        with self.assertRaises(ValueError):
            card.report(root)

    def test_independent_seed(self):
        root = self.receipts()
        path = root / (card.SEED_ADDS + "-pair.json")
        quality = root / (card.SEED_ADDS + "-quality.json")
        audit = root / "stack-seed43-audits.json"
        parent = root / "stack-seed43-parent.json"
        evidence = dict(
            seed=43,
            ranks=8,
            audit384=9634,
            audit768=9635,
            epochs=2,
            samples_per_epoch=1600,
            matched_across_crops=3200,
            matched_seed_bridge=1600,
            **{
                k + "_sha256": "a" * 64
                for k in (
                    "audit384",
                    "audit768",
                    "ordered_draws",
                    "heights",
                    "prefix_heights",
                    "recycles",
                )
            },
        )
        proof = dict(
            evidence,
            parent_job=9700,
            matched_parent_samples=1600,
            replay_ranks=8,
            parent_recycles_sha256="b" * 64,
            checkpoint_sha256="c" * 64,
        )
        write(audit, evidence)
        write(parent, proof)
        write(root / (card.LOOP_ADDS + "-pair.json"), combined_timing())
        common = dict(
            train_seed=43,
            parent_job=9700,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=9701,
            smoke_job=9513,
            receiver_loop=True,
        )
        pair = combined_timing() | common
        pair["original"]["job"], pair["fused"]["job"] = 9701, 9702
        score = _kernel_quality("fused", 9701, 9702, 9703) | common
        write(quality, score)
        with self.assertRaises(ValueError):
            card.report(root)
        write(path, pair)
        self.assertIn("Training seed 43", card.report(root))
        for field, wrong in (
            ("train_seed", 42),
            ("parent_job", 9701),
            ("audit384_job", 9635),
            ("audit_job", 9634),
            ("dispatch_reference", 9701),
            ("reference_job", 9310),
            ("receiver_loop", False),
            ("smoke_job", 9608),
        ):
            for filename, original in ((path, pair), (quality, score)):
                write(filename, original | {field: wrong})
                with self.assertRaises(ValueError):
                    card.report(root)
                write(filename, original)
        for field, wrong in (
            ("checkpoint_sha256", ""),
            ("replay_ranks", 16),
            ("matched_seed_bridge", 1599),
            ("parent_job", 9635),
        ):
            write(parent, proof | {field: wrong})
            with self.assertRaises(ValueError):
                card.report(root)
        write(parent, proof)
        write(audit, evidence | {"heights_sha256": "c" * 64})
        with self.assertRaises(ValueError):
            card.report(root)

    def test_softmax_increment(self):
        for loop in (False, True):
            root = self.receipts()
            data, panel = softmax_receipts(loop)
            path = root / (card.SOFTMAX + "-pair.json")
            quality = root / (card.SOFTMAX + "-quality.json")
            write(path, data)
            write(quality, panel)
            self.assertIn("Strided softmax", card.report(root))
            for change in (
                {"smoke_job": 9513},
                {"original_mode": "original"},
                {"stack_softmax_pair": False},
                {"receiver_loop": not loop},
            ):
                write(quality, panel | change)
                with self.assertRaises(ValueError):
                    card.report(root)
            write(quality, panel)
            data["fused"]["coverage"]["backwards"] -= 1
            write(path, data)
            with self.assertRaises(ValueError):
                card.report(root)

    def test_seed_softmax_with_allocations(self):
        from scripts.openbind.profiling import scorecard_allocations

        root = self.receipts()
        legacy, old_panel = softmax_receipts(True)
        write(root / (card.SOFTMAX + "-pair.json"), legacy)
        write(root / (card.SOFTMAX + "-quality.json"), old_panel)
        before = card.report(root)
        timing, quality, durations = seed_softmax_receipts(root)
        spec = card.SEED_SOFTMAX
        write(root / spec.quality, quality)
        with self.assertRaises(ValueError):
            card.report(root)
        path = root / f"{spec.timing}.json"
        write(path, timing)
        self.assertEqual(card.report(root), before)
        pairs = scorecard_allocations.expected(root)
        for job in spec.jobs:
            self.assertEqual(pairs[job][:2], ((9705, 9706), 8))
        first, last = durations["jobs"]
        for jobs in ([first], [last], [first, last | dict(elapsed_s=1)]):
            write(root / card.ALLOCATIONS, dict(version=1, jobs=jobs))
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                card.report(root)
        write(root / card.ALLOCATIONS, durations)
        (root / spec.quality).unlink()
        pending = card.report(root)
        self.assertEqual(pending.count("No panel"), before.count("No panel") + 1)
        self.assertIn("9705 → 9706", pending)
        self.assertIn('aria-label="Jobs 9705 and 9706"', pending)
        self.assertNotIn(spec.quality, pending)
        write(root / spec.quality, quality)
        page = card.report(root)
        self.assertIn("Training seed 43 · over ordered additions", page)
        self.assertIn(f'href="{spec.quality}">Panel 9714', page)
        self.assertIn("9612 → 9614", page)
        self.assertEqual(page.count("Strided softmax"), 2)

    def test_seed_softmax_guards(self):
        root = self.receipts()
        timing, quality, _ = seed_softmax_receipts(root)
        spec = card.SEED_SOFTMAX
        path = root / f"{spec.timing}.json"
        write(path, timing)
        self.assertEqual(card.seed_softmax_pair(root), spec)
        for name, bad in (
            ("stack-seed43-parent", dict(checkpoint_sha256="f" * 64)),
            ("stack-seed43-audits", dict(audit768=8050)),
            ("bias-softmax-768-upstream", dict(matches=39)),
        ):
            proof = root / f"{name}.json"
            write(proof, card.read(proof) | bad)
            with self.subTest(name=name), self.assertRaises(ValueError):
                card.seed_softmax_pair(root)
            proof.write_bytes((card.ROOT / proof.name).read_bytes())
        for key, value in (
            ("train_seed", 42),
            ("parent_job", 8051),
            ("audit_job", 9634),
            ("audit384_job", 9635),
            ("dispatch_reference", 9705),
            ("reference_job", 9310),
            ("smoke_job", 9513),
            ("original_mode", "original"),
            ("fused_mode", "ordered"),
            ("receiver_loop", False),
            ("stack_softmax_pair", True),
        ):
            with self.subTest(field=key):
                with self.assertRaises(ValueError):
                    card.timing(spec, 768, timing | {key: value})
                with self.assertRaises(ValueError):
                    card.panel(spec, 768, quality | {key: value})
        for row, changes in (
            (timing["fused"], dict(job=9707)),
            (timing["original"], dict(first_clip_calls=0)),
            (timing["original"]["coverage"], dict(ordered=76799)),
            (timing["fused"]["coverage"], dict(backwards=38399)),
            (timing["fused"]["receiver"]["warmup"], dict(deliveries=159)),
            (timing["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(changes=changes),
                mock.patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                card.timing(spec, 768, timing)
        (pair,) = quality["pairs"]
        for row, changes in (
            (quality, dict(quality_job=9706)),
            (quality, dict(background_delivery=False)),
            (pair, dict(original_job=9706, fused_job=9705)),
            (pair["per_seed"][4], dict(seed=3)),
        ):
            with (
                self.subTest(changes=changes),
                mock.patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                card.panel(spec, 768, quality)

    def test_block_pairs_registered_before_durations(self):
        from scripts.openbind.profiling import scorecard_allocations

        root = self.receipts()
        before = card.report(root)
        jobs, records = [], {}
        for spec in card.BLOCK_PAIRS:
            records[spec] = block_pair_receipts(root, spec)
            timing, _ = records[spec]
            write(root / f"{spec.timing}.json", timing)
            for role, job in zip(spec.roles, spec.jobs, strict=True):
                total = timing[role]["all_updates_seconds"]
                jobs.append(dict(job=job, ranks=spec.ranks, elapsed_s=int(total) + 60))
        self.assertEqual(card.report(root), before)
        accounting = scorecard_allocations.expected(root)
        for spec in records:
            for job in spec.jobs:
                self.assertEqual(accounting[job][:2], (spec.jobs, spec.ranks))
        jobs.sort(key=lambda row: row["job"])
        wrong_ranks = 16 if jobs[-1]["ranks"] == 8 else 8
        for bad in (jobs[:-1], jobs[:-1] + [jobs[-1] | dict(ranks=wrong_ranks)]):
            write(root / card.ALLOCATIONS, dict(version=1, jobs=bad))
            with self.assertRaises(ValueError):
                card.report(root)
        write(root / card.ALLOCATIONS, dict(version=1, jobs=jobs))
        pending = card.report(root)
        self.assertEqual(
            pending.count("No panel"), before.count("No panel") + len(records)
        )
        for spec, (timing, quality) in records.items():
            self.assertIn(f"{spec.jobs[0]} → {spec.jobs[1]}", pending)
            self.assertNotIn(spec.quality, pending)
            self.assertNotIn(f"{spec.timing}-blocks.json", pending)
            write(root / spec.quality, quality)
            write(root / f"{spec.timing}-blocks.json", block_receipt(spec, timing))
        page = card.report(root)
        for spec in records:
            self.assertIn(f'href="{spec.quality}"', page)
            self.assertIn(f'href="{spec.timing}-blocks.json"', page)
            self.assertIn(spec.context, page)
        self.assertEqual(page.count("12/12 faster 15-update blocks"), len(records))

    def test_block_evidence_binding(self):
        for spec in card.BLOCK_PAIRS:
            root = self.receipts()
            timing, quality = block_pair_receipts(root, spec)
            blocks = block_receipt(spec, timing)
            path = root / f"{spec.timing}-blocks.json"
            for file, data in ((root / spec.quality, quality), (path, blocks)):
                write(file, data)
                with self.assertRaises(ValueError):
                    card.report(root)
                file.unlink()
            write(root / f"{spec.timing}.json", timing)
            for bad in (dict(faster_blocks=0), dict(jobs=list(spec.jobs[::-1]))):
                write(path, blocks | bad)
                with self.assertRaises(ValueError):
                    card.report(root)
            if spec == card.SEED_OPT16:
                for key in ("training_sha256", "audit_sha256"):
                    write(path, blocks | {key: "a" * 64})
                    with self.assertRaises(ValueError):
                        card.report(root)
                write(path, blocks)
                audit = root / "stack16-seed43-audit.json"
                write(audit, card.read(audit) | dict(timed_valid_tokens=1611690))
                with self.assertRaises(ValueError):
                    card.groups(root)

    def test_dual_trial_first(self):
        root = self.receipts()
        spec = card.DUAL
        self.assertEqual(spec.jobs, (9812, 9811))
        self.assertEqual(spec.roles, ("original", "tiles"))
        self.assertEqual(spec.timing, "tpf-dual-768-pair")
        self.assertEqual(spec.quality, "tpf-dual-768-quality.json")
        timing, quality = block_pair_receipts(root, spec)
        write(root / f"{spec.timing}.json", timing)
        write(root / spec.quality, quality)
        jobs = [
            dict(job=9811, ranks=8, elapsed_s=2800),
            dict(job=9812, ranks=8, elapsed_s=2300),
        ]
        write(root / card.ALLOCATIONS, dict(version=1, jobs=jobs))
        page = card.report(root)
        self.assertIn("9812 → 9811", page)
        self.assertIn("Trial ran first with both cold builds", page)
        self.assertIn("installed control without custom hooks", page)
        self.assertIn("<b>Slurm</b> 2300 → 2800 s (−17.86%)", page)
        for bad in (dict(quality_job=9812), dict(smoke_job=9712)):
            with self.assertRaises(ValueError):
                card.panel(spec, 768, quality | bad)
        with (
            mock.patch.dict(quality["pairs"][0], original_job=9811, tiles_job=9812),
            self.assertRaises(ValueError),
        ):
            card.panel(spec, 768, quality)

    def test_block_pair_routes(self):
        for spec in card.BLOCK_PAIRS:
            timing, quality = block_pair_receipts(self.receipts(), spec)
            trial = timing[spec.roles[1]]
            changes = [
                (timing, dict(smoke_job=9530)),
                (trial, dict(job=spec.jobs[0])),
                (trial["receiver"]["warmup"], dict(deliveries=0)),
                (timing["comparison"], dict(matched_replay_ranks=7)),
            ]
            if spec == card.SEED_OPT16:
                changes.extend(
                    [
                        (timing, dict(optimizer_smoke_job=9622)),
                        (timing, dict(parent_job=8433)),
                        (timing, dict(audit_job=8432)),
                        (timing, dict(same_pair_placement=False)),
                        (timing, dict(reference_job=9368)),
                        (timing, dict(matched_chunk_heights=3199)),
                        (trial, dict(first_clip_calls=True)),
                        (trial, dict(timed_valid_tokens=1611690)),
                    ]
                )
            elif spec == card.ADDS16:
                changes.extend(
                    [
                        (timing, dict(additions_smoke_job=9513)),
                        (timing, dict(trial_first=False)),
                        (trial["coverage"], dict(fused=76800)),
                        (timing["original"]["coverage"], dict(fused=1)),
                        (trial["receiver"]["timed"], dict(deliveries=2879)),
                    ]
                )
            elif spec in (card.INDEX_OPTIMIZER, card.SEED_INDEX_OPTIMIZER):
                changes.extend(
                    [
                        (timing, dict(optimizer_smoke_job=9968)),
                        (trial, dict(first_clip_calls=0)),
                        (timing["compiled"], dict(first_clip_calls=1)),
                        (timing["compiled"]["coverage"], dict(fused=0)),
                        (trial, dict(first_batch_checks=3)),
                    ]
                )
            elif spec == card.INDEX_ADDS:
                changes.extend(
                    [
                        (timing, dict(combined_smoke_job=9721)),
                        (timing, dict(index_smoke_job=9968)),
                        (trial, dict(first_index_calls=0)),
                        (timing["original"], dict(first_batch_checks=0)),
                        (trial["coverage"], dict(fused=1)),
                    ]
                )
            elif spec == card.PLAIN_ADDS:
                changes.extend(
                    [
                        (timing, dict(receiver_loop=True)),
                        (timing, dict(softmax=True)),
                        (timing, dict(parent_job=8051)),
                        (trial, dict(first_clip_calls=1)),
                        (trial["coverage"], dict(fused=0)),
                    ]
                )
            elif spec in (card.INDEX16, card.SEED_INDEX16):
                changes.extend(
                    [
                        (timing, dict(index_smoke_job=9721)),
                        (timing, dict(matched_chunk_heights=3199)),
                        (timing, dict(parent_job=8051)),
                        (trial, dict(first_clip_calls=1)),
                        (trial, dict(first_index_calls=8)),
                        (trial, dict(timed_valid_tokens=1611689)),
                        (timing["control"], dict(first_index_calls=False)),
                        (trial["power"], dict(updates=2879)),
                        (trial["node_telemetry"][1], dict(gpu=0)),
                    ]
                )
            elif spec in (card.INDEX_BATCH, card.REVERSE_INDEX, card.SEED_INDEX):
                changes.extend(
                    [
                        (timing, dict(smoke_job=9452)),
                        (trial, dict(first_batch_checks=0)),
                        (trial, dict(first_index_calls=0)),
                        (trial, dict(timed_valid_tokens=810929)),
                        (timing["control"], dict(first_batch_checks=1)),
                        (timing["comparison"], dict(compiled_calls_per_run=0)),
                    ]
                )
            elif spec in (card.DUAL, card.SEED_DUAL, card.OVERLAP, card.SEED_OVERLAP):
                control = timing["original"]
                changes.extend(
                    [
                        (timing, dict(smoke_job=9712)),
                        (control["coverage"], dict(custom_hooks=1)),
                        (control["coverage"], dict(custom_build=False)),
                        (control["receiver"]["warmup"], dict(deliveries=159)),
                        (control["receiver"]["timed"], dict(deliveries=1439)),
                        (trial["receiver"]["timed"], dict(deliveries=1440.0)),
                        (trial["coverage"], dict(attention_joint_backward=166399)),
                        (trial["coverage"], dict(multiplication_joint_forward=571583)),
                        (trial["coverage"], dict(multiplication_rng_checks=1)),
                    ]
                )
            elif spec in (card.TRI, card.SEED_TRI):
                changes.extend(
                    [
                        (timing, dict(smoke_job=9571)),
                        (trial["coverage"], dict(joint_forward=571583)),
                        (trial["coverage"], dict(stock64_forward=87935)),
                        (trial["coverage"], dict(backward=166399)),
                        (trial["coverage"], dict(rng_checks=True)),
                        (timing["original"]["coverage"], dict(joint_forward=1)),
                    ]
                )
            elif spec == card.TPF_SLOT:
                changes.extend(
                    [
                        (timing, dict(window_job=9672)),
                        (trial["coverage"], dict(copy_count=1)),
                        (trial["coverage"], dict(storage_rebindings=287999)),
                        (trial["coverage"], dict(memory_samples=4799)),
                        (trial["coverage"], dict(min_free_bytes=7 * 2**30)),
                        (trial["coverage"], dict(alloc_retries=False)),
                    ]
                )
            else:
                changes.extend(
                    [
                        (trial["coverage"], dict(backward=76799)),
                        (trial["coverage"], dict(direct=263807)),
                        (trial["checkpoint"], dict(adam_slots=4146)),
                        (trial, dict(first_clip_calls=1)),
                    ]
                )
            for row, bad in changes:
                with (
                    self.subTest(jobs=spec.jobs, bad=bad),
                    mock.patch.dict(row, bad),
                    self.assertRaises(ValueError),
                ):
                    card.timing(spec, 768, timing)
            diagnostic = {
                card.PLAIN_ADDS: "dispatch_reference",
                card.TPF_SLOT: "window_job",
                card.BIAS_NORM: "screen_job",
                card.TRI: "reference_job",
                card.DUAL: "reference_job",
                card.OVERLAP: "reference_job",
                card.SEED_DUAL: "dispatch_reference",
                card.SEED_OVERLAP: "dispatch_reference",
                card.SEED_TRI: "dispatch_reference",
                card.INDEX_BATCH: "reference_job",
                card.REVERSE_INDEX: "reference_job",
                card.INDEX16: "index_smoke_job",
                card.SEED_INDEX16: "index_smoke_job",
                card.ADDS16: "additions_smoke_job",
                card.INDEX_ADDS: "combined_smoke_job",
                card.INDEX_OPTIMIZER: "optimizer_smoke_job",
                card.SEED_INDEX_OPTIMIZER: "dispatch_reference",
                card.SEED_INDEX: "dispatch_reference",
                card.SEED_OPT16: "optimizer_smoke_job",
            }[spec]
            pair = quality["pairs"][0]
            for row, bad in (
                (quality, dict(smoke_job=9530)),
                (quality, {diagnostic: 0}),
                (quality, dict(train_seed=43 if quality["train_seed"] == 42 else 42)),
                (quality, dict(quality_job=spec.jobs[1])),
                (quality, dict(background_delivery=False)),
                (pair, {spec.roles[0] + "_job": spec.jobs[1]}),
                (pair["per_seed"][0], dict(seed=False)),
            ):
                with (
                    self.subTest(jobs=spec.jobs, bad=bad),
                    mock.patch.dict(row, bad),
                    self.assertRaises(ValueError),
                ):
                    card.panel(spec, 768, quality)

    @staticmethod
    def retained_receipts(spec):
        prior = card.GROUPS[384][2]
        timing = archive(prior)
        panel = card.read(card.ROOT / prior.quality)
        for data in (timing, panel):
            data.update(
                retained_index_384=True,
                suffix_receiver_384=True,
                cpu_job=9330,
                matched_samples=1600,
            )
        for i, role in enumerate(spec.roles):
            timing[role].update(
                job=spec.jobs[i],
                retained_blocks=16,
                first_batch_attention=418,
                first_batch_cueq_attention=344,
                first_batch_cueq_multiply=296,
                first_index_calls=8 * i,
                first_batch_checks=4 * i,
            )
        panel.update(quality_job=spec.jobs[1] + 1, index_smoke_job=10056)
        (pair,) = panel["pairs"]
        del pair["suffix_receiver_384"], pair["suffix_job"]
        pair.update(control_job=spec.jobs[0], index_job=spec.jobs[1])
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row["index"] = row.pop("suffix")
        return timing, panel

    def test_indexing_with_retention(self):
        spec = card.RETAINED_INDEX._replace(jobs=(11001, 11002))
        prior = card.GROUPS[384][2]
        timing, panel = self.retained_receipts(spec)
        card.timing(spec, 384, timing)
        card.panel(spec, 384, panel)
        root = self.receipts()
        write(root / (spec.timing + ".json"), timing)
        name = spec.timing + "-blocks.json"
        blocks = block_receipt(spec, timing)
        write(root / name, blocks)
        self.assertIn(name, card.row(spec, 384, root, {}))
        write(root / name, blocks | dict(jobs=list(spec.jobs[::-1])))
        with self.assertRaises(ValueError):
            card.row(spec, 384, root, {})
        for key, value in (
            ("retained_blocks", 0),
            ("first_batch_attention", 434),
            ("first_batch_checks", False),
            ("first_index_calls", 8),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                card.timing(
                    spec, 384, timing | {"baseline": timing["baseline"] | {key: value}}
                )
        for edit in (
            dict(retained_blocks=0),
            dict(index_smoke_job=9157),
            dict(suffix_first=True),
            dict(retained_index_384=False),
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                card.panel(spec, 384, panel | edit)
        with self.assertRaises(ValueError):
            card.route(prior, 384, timing)

    def test_reuse_in_both_orders(self):
        root = self.receipts()
        for reverse, stem in enumerate(card.REUSE_PAIRS):
            timing, panel = reuse_receipts(reverse)
            path = root / f"{stem}.json"
            quality = root / f"{stem}-quality.json"
            write(quality, panel)
            with self.assertRaises(ValueError):
                card.report(root)
            write(path, timing)
            self.assertIn("Reuse loss calculations", card.report(root))
            for edit in (
                {"reuse_smoke_job": 9034},
                {"reuse_first": not reverse},
                {"suffix_gc": True},
                {"reuse_gc": False},
            ):
                write(path, timing | edit)
                with self.assertRaises(ValueError):
                    card.report(root)
            for edit in (
                {"preparations": 1599},
                {"first_batch_preparations": 0},
                {"retained_blocks": 16},
                {"first_batch_attention": 418},
            ):
                write(path, timing | {"candidate": timing["candidate"] | edit})
                with self.assertRaises(ValueError):
                    card.report(root)
            write(path, timing)
            write(quality, panel | {"quality_job": 9604})
            with self.assertRaises(ValueError):
                card.report(root)
            write(quality, panel)

    def test_depth_timing_and_optional_panel(self):
        root = self.receipts()
        original = card.report(root)
        timing = root / "zip16-bounded-depth.json"
        quality = root / "zip16-bounded-depth-quality.json"
        receipt, panel = depth_receipts()
        self.assertNotIn("12 → 16", original)
        write(quality, panel)
        with self.assertRaises(ValueError):
            card.report(root)
        quality.unlink()
        write(timing, receipt)
        page = card.report(root)
        self.assertIn("Prefetch depth 12 → 16", page)
        self.assertIn("9634 → 9632", page)
        self.assertNotIn("<span>Prefetch depth 12</span>", page)
        self.assertEqual(page.count("No panel"), original.count("No panel") + 1)
        write(quality, panel)
        write(root / "stack-loop-adds-768-pair.json", combined_timing())
        write(root / "stack-loop-adds-768-quality.json", combined_quality())
        page = card.report(root)
        self.assertIn('href="zip16-bounded-depth-quality.json"', page)
        self.assertIn("Panel 9635", page)
        self.assertIn("−0.000062", page)
        self.assertIn("9601 → 9603", page)
        self.assertEqual(page.count("No panel"), original.count("No panel"))
        self.assertEqual(page, card.report(root))
        receipt["depth16"]["job"] = 9601
        write(timing, receipt)
        with self.assertRaises(ValueError):
            card.groups(root)
        for path in (timing, quality, *root.glob("stack-loop-adds-*.json")):
            path.unlink()
        self.assertEqual(card.report(root), original)

    def test_depth_identity_and_arithmetic(self):
        root = self.receipts()
        timing, quality = depth_receipts()
        path = root / "zip16-bounded-depth.json"
        write(path, timing)
        spec = card.depth_pair(root)
        self.assertEqual((spec.jobs, spec.ranks), ((9634, 9632), 16))
        self.assertEqual(spec.roles, ("depth12", "depth16"))
        card.timing(spec, 384, timing | dict(same_reference_placement=True))
        for bad in (
            dict(crop=768),
            dict(nodes=1),
            dict(world_size=8),
            dict(per_node=4),
            dict(zip16_bounded=1),
            dict(cpu_job=9372),
            dict(reference_job=9392),
            dict(zip16_depth_pair=False),
            dict(decoder_cpu_job=9548),
            dict(depth_order=[12, 16]),
            dict(depth_order=[16.0, 12]),
            dict(matched_samples=1600),
            dict(depth=12),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                card.timing(spec, 384, timing | bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                card.panel(spec, 384, quality | bad)
        for change in (
            lambda r: r.update(same_reference_placement=1),
            lambda r: r["depth16"].update(job=9590),
            lambda r: r["depth12"].update(job=9631),
            lambda r: r["depth16"].update(job=9632.0),
            lambda r: r["depth16"].update(depth=12),
            lambda r: r["depth12"].update(node_telemetry=[]),
            lambda r: r["depth12"]["power"].update(intervals=0),
            lambda r: r["depth12"]["receiver"]["warmup"].update(deliveries=319),
            lambda r: r["depth16"]["receiver"]["timed"].update(deliveries=2879),
            lambda r: r["depth16"]["receiver"]["timed"].update(unpinned=100),
            lambda r: r["depth12"]["queue_resources"].update(samples=127),
            lambda r: r["depth16"]["stream"]["201_400"].update(native_members=1),
            lambda r: r["comparison"].update(candidate_depth=12),
            lambda r: r["comparison"].update(baseline_depth=16),
            lambda r: r["comparison"].update(all_updates_saved_s=0),
            lambda r: r["comparison"].update(throughput_pct=0),
            lambda r: r["depth12"].update(all_updates_seconds=float("nan")),
        ):
            bad, _ = depth_receipts()
            change(bad)
            write(path, bad)
            with self.assertRaises(ValueError):
                card.depth_pair(root)
        for change in (
            lambda r: r.update(quality_job=9634),
            lambda r: r.update(checkpoint_step=400.0),
            lambda r: r.update(train_seed=43),
            lambda r: r["pairs"][0].update(depth12_job=9632, depth16_job=9634),
            lambda r: r["pairs"][0].update(depth16_job=9631),
            lambda r: r["pairs"][0]["per_seed"][0].update(delta=0.0),
            lambda r: r["pairs"][0]["selection"].update(sync=1),
        ):
            _, bad = depth_receipts()
            change(bad)
            with self.assertRaises(ValueError):
                card.panel(spec, 384, bad)

    def test_allocation_rows(self):
        root = self.receipts()
        write(root / "stack16-delivery-768.json", stack16())
        write(root / "stack-loop-adds-768-pair.json", combined_timing())
        path = root / card.ALLOCATIONS
        before = card.report(root)
        self.assertNotIn("Slurm", before)
        write(path, dict(version=1, jobs=[]))
        self.assertEqual(before, card.report(root))
        jobs = [
            dict(job=9482, ranks=8, elapsed_s=1045),
            dict(job=9483, ranks=8, elapsed_s=1060),
            dict(job=9551, ranks=16, elapsed_s=2400),
            dict(job=9552, ranks=16, elapsed_s=2420),
            dict(job=9601, ranks=8, elapsed_s=2296),
            dict(job=9603, ranks=8, elapsed_s=2231),
        ]
        write(path, dict(version=1, jobs=jobs))
        page = card.report(root)
        self.assertEqual(page.count('class="allocation"'), 3)
        self.assertEqual(page.count('href="scorecard-allocations.json"'), 1)
        for label in (
            'aria-label="Jobs 9483 and 9482"',
            "1060 → 1045 s (+1.44%)",
            "200 updates</b> 829.2 → 813.0 s",
            "Other time</b> +1.1 s",
            "2400 → 2420 s (−0.83%)",
            "2296 → 2231 s (+2.91%)",
            "±1 s",
            "runtime staging and postchecks",
            "Queue time is excluded",
        ):
            self.assertIn(label, page)
        self.assertEqual(page, card.report(root))
        path.unlink()
        self.assertEqual(before, card.report(root))

    def test_reject_mismatched_allocations(self):
        root = self.receipts()
        path = root / card.ALLOCATIONS
        a = dict(job=9515, ranks=16, elapsed_s=1182)
        b = dict(job=9516, ranks=16, elapsed_s=1174)
        valid = dict(version=1, jobs=[a, b])
        for bad in (
            dict(valid, version=True),
            dict(valid, version=2),
            dict(valid, extra=True),
            dict(valid, jobs={}),
            dict(valid, jobs=[a]),
            dict(valid, jobs=[b]),
            dict(valid, jobs=[b, a]),
            dict(valid, jobs=[a, a, b]),
            dict(valid, jobs=[a, b, dict(b, job=9999)]),
            dict(valid, jobs=[dict(a, job=9551), dict(b, job=9552)]),
            *(
                dict(valid, jobs=[a, dict(b, **patch)])
                for patch in (
                    dict(ranks=8),
                    dict(ranks=16.0),
                    dict(job=9516.0),
                    dict(elapsed_s=True),
                    dict(elapsed_s=1174.0),
                    dict(elapsed_s=0),
                    dict(elapsed_s=920),
                    dict(extra=1),
                )
            ),
        ):
            write(path, bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                card.report(root)
        path.unlink()
        path.symlink_to("missing")
        with self.assertRaises(ValueError):
            card.report(root)
        path.unlink()
        write(path, valid)
        spec = card.GROUPS[384][-1]
        for role, field, value in (
            ("sync", "all_updates_seconds", float("inf")),
            ("receive", "all_updates_seconds", 700),
            ("receive", "warmup_seconds", 1),
            ("comparison", "all_updates_saved_s", 0),
        ):
            bad = archive(spec)
            bad[role][field] = value
            write(root / (spec.timing + ".json"), bad)
            with self.subTest(field=field), self.assertRaises(ValueError):
                card.report(root)

    def test_published(self):
        page = card.report()
        cli = subprocess.check_output(
            [sys.executable, "-BS", "-m", card.__name__], text=True
        )
        self.assertEqual(cli, page + "\n")
        self.assertNotRegex(page, r"<script|https?://|worker-|sha256")
        for label in (
            "Never multiply percentages across jobs",
            "Tensor Core utilization",
            "700 W limit",
            "9483 → 9482",
            "679.2 → 693.7",
            "+2.12%",
            "−419 ms",
            "−0.000174",
            "24.30 → 53.61",
            "2 → 7 clips",
            "+49 ms",
            "9515 → 9516",
            "+428 ms",
            "−0.000062",
            "+0.000269",
            "−0.000482",
            "9490 → 9491",
            "−225.0 ms",
            "500 → 505 W",
        ):
            self.assertIn(label, page)
        links = re.findall('href="([^"]+)"', page)
        self.assertEqual(links.count("stack-receive-768-quality.json"), 2)
        self.assertEqual(
            links.count("power-repeat.html"),
            int((card.ROOT / "power-repeat.html").is_file()),
        )
        for link in links:
            if link != "power-repeat.html":
                self.assertRegex(link, r"^[a-z0-9-]+\.json$")
            self.assertTrue((card.ROOT / link).is_file())
        self.assertEqual(page.count('<th scope="col">'), 2 * len(card.HEAD))
        self.assertIn("content:attr(data-label)", page)
        self.assertEqual(
            page.count("<td data-label="), page.count('<th scope="row">') * 6
        )

    def test_joint_readings_by_pair(self):
        root = self.receipts()
        write(root / "stack16-delivery-768.json", stack16())
        write(root / "zip16-bounded-depth.json", depth_receipts()[0])
        page = card.report(root)
        self.assertIn("100% and ≥630 W", page)
        self.assertIn("out of all timed readings across GPUs", page)
        self.assertIn("cannot establish sustained use or useful throughput", page)
        fractions = re.findall('<small class="readings">(.*?)</small>', page)
        self.assertEqual(len(fractions), page.count('<th scope="row">'))

        def text(fragment, hidden):
            fragment = re.sub(f"<span {hidden}>.*?</span>", "", fragment)
            return " ".join(re.sub("<[^>]*>", "", fragment).split())

        visible = [text(f, 'class="sr"') for f in fractions]
        spoken = [text(f, 'aria-hidden="true"') for f in fractions]
        self.assertEqual(visible[0], "0/2897 → 0/2833")
        self.assertIn("0/2848 → 0/2792", visible)  # Nested hardware receipts.
        self.assertEqual(visible.count("0/6474 → 0/6400"), 2)
        self.assertIn("799/7328 → 791/7103", visible)
        self.assertEqual(visible[-1], "630/14816 → 630/14816")
        for visual, accessible in zip(visible, spoken, strict=True):
            a, b = visual.replace("/", " of ").split(" → ")
            self.assertEqual(accessible, f"Control {a} readings. Trial {b} readings.")

    def test_impossible_joint_counts(self):
        for crop, spec, field, changes in (
            (384, card.GROUPS[384][0], "power", {"full_and_90pct": True}),
            (384, card.GROUPS[384][0], "power", {"full_activity": 2898}),
            (384, card.GROUPS[384][2], "hardware", {"full_and_90pct": 1182}),
            (384, card.GROUPS[384][2], "hardware", {"full_near_limit": 1}),
            (768, card.GROUPS[768][0], "power", {"samples": 7328.0}),
            (768, card.GROUPS[768][0], "power", {"samples": 7329}),
            (768, card.GROUPS[768][0], "power", {"full_near_limit": -1}),
            (768, card.GROUPS[768][0], "power", {"near_limit": 798}),
            (768, card.GROUPS[768][0], "power", {"near_limit": 7328}),
        ):
            timing = archive(spec)
            timing[spec.roles[0]][field].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                card.timing(spec, crop, timing)
        for key in ("full_near_limit", "full_gpu", "samples"):
            timing = stack16()
            del timing["sync"]["power"][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                card.timing(card.GROUPS[768][-1], 768, timing)

    def test_optional_receipts(self):
        root = self.receipts()
        missing = card.report(root)
        self.assertIn("Timing unavailable", missing)
        self.assertEqual(missing.count("No panel"), 7)
        self.assertNotIn('href="stack16-delivery-768.json"', missing)
        reverse_spec = card.GROUPS[384][3]
        timing, quality = reverse()
        write(root / (reverse_spec.timing + ".json"), timing)
        self.assertEqual(card.report(root).count("No panel"), 8)
        write(root / reverse_spec.quality, quality)
        for spec in card.FREEZE_PAIRS:
            data, quality = freeze_receipts(spec)
            write(root / (spec.timing + ".json"), data)
            write(root / spec.quality, quality)
        spec = card.RETAINED_INDEX
        timing, panel = self.retained_receipts(spec)
        write(root / (spec.timing + ".json"), timing)
        write(root / spec.quality, panel)
        for spec in card.GROUPS[768][3:]:
            # Reuse a real summary layout under synthetic job IDs.
            if spec == card.JOINT:
                write(root / (spec.timing + ".json"), joint_timing())
                write(root / spec.quality, joint_quality())
                continue
            if spec.ranks == 16:
                record = stack16()
            elif spec.roles == card.ADD_ROLES:
                record = archive(spec)
            else:
                record = archive(card.GROUPS[768][2])
                x, y = record.pop("compiled"), record.pop("batched")
                record.update(zip(spec.roles, (x, y), strict=True))
            for key, job in zip(spec.roles, spec.jobs, strict=True):
                record[key]["job"] = job
            write(root / (spec.timing + ".json"), record)
            panel = card.read(card.ROOT / "stack-receive-768-quality.json")
            pair = panel["pairs"][0]
            del pair["receiver_loop"]
            if spec.ranks == 16:
                panel.update(nodes=2, per_node=8, reference_job=9368)
            else:
                panel["background_delivery"] = True
            for key, old, job in zip(spec.roles, card.DELIVERY, spec.jobs, strict=True):
                del pair[old + "_job"]
                pair[key + "_job"] = job
                for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                    row[key] = row.pop(old)
            panel.update(
                world_size=spec.ranks,
                quality_job=spec.jobs[1] + 100,
                checkpoints=2,
                evaluations=10,
                pairs=[pair],
            )
            write(root / spec.quality, panel)
        complete = card.report(root)
        self.assertNotIn("Timing unavailable", complete)
        self.assertEqual(complete.count("No panel"), 7)
        self.assertEqual(complete.count("+0.000269"), 3)
        self.assertIn("9570 → 9569", complete)
        self.assertIn("Delivery + scheduled GC · trial first", complete)
        self.assertIn('href="zip-wide-12-suffix-gc-reverse-quality.json"', complete)
        self.assertIn("866.3 → 866.3", complete)
        for name in (
            "stack-head-768",
            "stack-adds-768",
            "stack16-delivery-768",
            "stack-joint-768",
        ):
            self.assertIn(f'href="{name}-quality.json"', complete)
        delivery = card.GROUPS[768][-1]
        wrong_reference = dict(card.read(root / delivery.quality), reference_job=9310)
        with self.assertRaises(ValueError):
            card.panel(delivery, 768, wrong_reference)

    def test_joint_coverage_and_accounting(self):
        root = self.receipts()
        timing = root / "stack-joint-768-pair.json"
        quality = root / "stack-joint-768-quality.json"
        self.assertIn("Joint attention tiles (9573 → 9574)", card.report(root))
        write(quality, joint_quality())
        with self.assertRaises(ValueError):
            card.report(root)
        quality.unlink()
        receipt = joint_timing()
        write(timing, receipt)
        page = card.report(root)
        self.assertIn(f'href="{timing.name}"', page)
        self.assertNotIn(f'href="{quality.name}"', page)
        write(quality, joint_quality())
        jobs = [
            dict(
                job=arm["job"], ranks=8, elapsed_s=int(arm["all_updates_seconds"]) + 100
            )
            for arm in (receipt["original"], receipt["tiles"])
        ]
        write(root / card.ALLOCATIONS, dict(version=1, jobs=jobs))
        page = card.report(root)
        self.assertIn('aria-label="Jobs 9573 and 9574"', page)
        self.assertIn(f'href="{quality.name}"', page)
        self.assertIn("+0.000810", page)
        for change in (
            lambda r: r.update(smoke_job=9513),
            lambda r: r.update(reference_job=9344),
            lambda r: r.update(receiver_loop=False),
            lambda r: r["comparison"].update(graphs_per_rank=True),
            lambda r: r["comparison"].update(compiled_calls_per_run=51199),
            lambda r: r["original"].update(first_clip_calls=1),
            lambda r: r["tiles"].update(job=9573),
            lambda r: r["original"]["receiver"]["warmup"].update(deliveries=159),
            lambda r: r["tiles"]["receiver"]["timed"].update(deliveries=1439),
            lambda r: r["original"]["coverage"].update(joint_forward=False),
            lambda r: r["original"]["coverage"].update(joint_backward=1),
            lambda r: r["tiles"]["coverage"].update(
                stock16_forward=87935, joint_forward=571585
            ),
            lambda r: r["tiles"]["coverage"].update(stock16_backward=25599),
            lambda r: r["tiles"]["coverage"].update(joint_backward=166399),
            lambda r: r["tiles"]["coverage"].update(recycles=2295),
            lambda r: r["tiles"]["coverage"].update(rank_updates=1599),
            lambda r: r["tiles"]["coverage"].update(joint16=1),
        ):
            bad = joint_timing()
            change(bad)
            with self.assertRaises(ValueError):
                card.timing(card.JOINT, 768, bad)

    def test_combined_panel_and_timing(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for group in card.GROUPS.values():
            for p in group:
                if not p.optional or p.roles == card.ADD_ROLES:
                    write(root / (p.timing + ".json"), archive(p))
        before = card.report(root)
        timing = root / "stack-loop-adds-768-pair.json"
        quality = root / "stack-loop-adds-768-quality.json"
        self.assertNotIn("9601 → 9603", before)
        write(quality, combined_quality())
        with self.assertRaises(ValueError):
            card.report(root)
        quality.unlink()
        write(timing, combined_timing())
        one = card.report(root)
        self.assertIn("Delivery · batched optimizer", one)
        self.assertIn("9601 → 9603", one)
        self.assertEqual(one.count("No panel"), before.count("No panel") + 1)
        write(quality, combined_quality())
        both = card.report(root)
        self.assertIn('href="stack-loop-adds-768-quality.json"', both)
        self.assertLess(both.index("9518 → 9519"), both.index("9601 → 9603"))
        self.assertEqual(both.count("No panel"), before.count("No panel"))
        self.assertEqual(both.count("+3.54%"), 2)
        for change in (
            lambda r: r.pop("receiver_loop"),
            lambda r: r.update(receiver_loop=1),
            lambda r: r.update(unexpected=True),
            lambda r: r.update(reference_job=9368),
            lambda r: r.update(smoke_job=9510),
            lambda r: r["original"].update(job=9572),
            lambda r: r["original"].update(job=9573),
            lambda r: r["original"].update(job=9601.0),
            lambda r: r["fused"].update(job=9600),
            lambda r: r["fused"].update(first_clip_calls=True),
            lambda r: r["original"].pop("first_clip_calls"),
            lambda r: r["original"]["coverage"].update(original=76799),
            lambda r: r["fused"]["coverage"].update(original=76800, fused=0),
            lambda r: r["comparison"].update(matched_replay_ranks=7),
            lambda r: r["comparison"].update(throughput_pct=3.54),
        ):
            bad = combined_timing()
            change(bad)
            write(timing, bad)
            with self.assertRaises(ValueError):
                card.loop_adds(root)
        write(timing, combined_timing())
        for change in (
            lambda r: r.pop("receiver_loop"),
            lambda r: r.update(background_delivery=False),
            lambda r: r.update(unexpected=True),
            lambda r: r.update(quality_job=9603),
            lambda r: r["pairs"][0].update(original_job=9602),
            lambda r: r["pairs"][0].update(fused_job=9519),
            lambda r: r["pairs"][0].update(receiver_loop=True),
        ):
            bad = combined_quality()
            change(bad)
            write(quality, bad)
            with self.assertRaises(ValueError):
                card.report(root)
        timing.unlink()
        quality.unlink()
        self.assertEqual(before, card.report(root))

    def test_reverse_and_stack16_routing(self):
        suffix = card.GROUPS[384][3]
        for key in ("suffix_gc", "suffix_first"):
            timing, q = reverse()
            timing[key] = q[key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                card.timing(suffix, 384, timing)
            with self.subTest(key=key), self.assertRaises(ValueError):
                card.panel(suffix, 384, q)
        timing, q = reverse()
        timing["candidate"]["gen2"]["explicit"] = 16
        q["pairs"][0].update(control_job=9569, suffix_job=9570)
        with self.assertRaises(ValueError):
            card.timing(suffix, 384, timing)
        with self.assertRaises(ValueError):
            card.panel(suffix, 384, q)
        delivery = card.GROUPS[768][-1]
        for key, bad in (("reference_job", 9310), ("compiled_calls_per_arm", 51200)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                card.timing(delivery, 768, dict(stack16(), **{key: bad}))

    def test_wrong_pair_or_arithmetic(self):
        spec = card.GROUPS[384][0]
        for key, field, value in (
            ("control", "job", 9482),
            ("scheduled", "valid_tokens_per_second", 0),
            ("scheduled", "seconds_per_update", float("nan")),
            ("scheduled", "timed_valid_tokens", 494280),
            ("comparison", "throughput_pct", 2.13),
            ("comparison", "p95_saved_s", -0.419),
            ("comparison", "seconds_saved_per_update", 0.084),
        ):
            timing = archive(spec)
            timing[key][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                card.timing(spec, 384, timing)
        for part, field, value in (
            ("power", "limit_w", 600),
            ("telemetry", "watts", True),
            ("telemetry", "gpu", 101),
        ):
            timing = archive(spec)
            timing["control"][part][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                card.timing(spec, 384, timing)
        suffix = card.GROUPS[384][2]
        timing = archive(suffix)
        timing["candidate"]["hardware"]["tokens_s"] += 0.1
        with self.assertRaises(ValueError):
            card.timing(suffix, 384, timing)

    def test_reject_mismatched_panel(self):
        optimizer = card.GROUPS[768][2]
        record = dict(
            card.read(card.ROOT / optimizer.quality), background_delivery=False
        )
        with self.assertRaises(ValueError):
            card.panel(optimizer, 768, record)
        spec = card.GROUPS[768][0]
        for field in ("seed", "delta", "role", "mean", "duplicate", "receiver_loop"):
            record = card.read(card.ROOT / spec.quality)
            pair = record["pairs"][0]
            if field == "role":
                pair["sync_job"] = 9358
            elif field == "duplicate":
                record["pairs"][1] = pair
            elif field == "receiver_loop":
                pair[field] = True
            elif field == "mean":
                pair["selection"]["sync"] -= 0.01
                pair["selection"]["delta"] += 0.01
            else:
                pair["per_seed"][0][field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                card.panel(spec, 768, record)
