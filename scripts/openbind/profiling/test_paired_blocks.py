"""Check cumulative rank timing and destructive influence of one tail."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import paired_blocks as t


def pair():
    return [
        [[seconds * t.WIDTH] * t.RANKS for _ in range(t.BLOCKS)]
        for seconds in (4.125, 4.0)
    ]


class TimingTest(unittest.TestCase):
    def test_cumulative_wall_time(self):
        x = pair()
        for i, block in enumerate(x[0]):
            block[i % 2] += 3
        report = t.summarize(x, [4.225, 4.0])
        self.assertAlmostEqual(report["saved_ms"], 225)
        self.assertEqual(report["faster_blocks"], 12)
        self.assertAlmostEqual(report["blocks"][0]["saved_ms"], 325)
        self.assertAlmostEqual(report["omissions"][1]["min_saved_ms"], 225)

    def test_two_host_compiled_delivery(self):
        blocks = [[row * 2 for row in arm] for arm in pair()]
        q = dict(
            crop=768,
            jobs=[9551, 9552],
            rank_seconds=blocks,
            **t.summarize(blocks, [4.125, 4], world=16),
        )
        data = dict(
            crop=768,
            world_size=16,
            depth=8,
            updates=200,
            timed_updates=180,
            reference_job=9368,
            smoke_job=9367,
            nodes=2,
            per_node=8,
            matched_samples=3200,
            matched_chunk_heights=3200,
            compiled_calls_per_arm=102400,
            sync=dict(job=9551, seconds_per_update=4.125),
            receive=dict(
                job=9552,
                seconds_per_update=4,
                receiver=dict(warmup=dict(deliveries=320), timed=dict(deliveries=2880)),
            ),
        )
        self.assertIs(t.verify(q, data), q)
        for field in ("compiled_calls_per_arm", "matched_chunk_heights", "smoke_job"):
            with self.assertRaises(ValueError):
                t.verify(q, data | {field: 0})
        data["receive"]["receiver"]["timed"]["deliveries"] = 1440
        with self.assertRaises(ValueError):
            t.verify(q, data)

    def test_two_host_optimizer(self):
        from scripts.openbind.profiling import stack16_optimizer as reader

        routes = list(zip(reader.SIDES, reader.KEYS, strict=True))
        plan = dict(
            crop=768, case="stack16-optimizer", jobs=[[*r, "off"] for r in routes]
        )
        self.assertEqual(
            t._reader(plan), (reader.extract, ("compiled", "batched"), routes)
        )
        blocks = [[row * 2 for row in arm] for arm in pair()]
        q = dict(
            crop=768,
            jobs=[9623, 9624],
            rank_seconds=blocks,
            **t.summarize(blocks, [4.125, 4], world=16),
        )
        data = dict(
            crop=768,
            world_size=16,
            depth=8,
            updates=200,
            timed_updates=180,
            reference_job=9368,
            smoke_job=9367,
            optimizer_smoke_job=9622,
            nodes=2,
            per_node=8,
            matched_samples=3200,
            matched_prefix_heights=80,
            matched_chunk_heights=3200,
            compiled_calls_per_arm=102400,
            graphs_per_rank=1,
            background_delivery=True,
            comparison=dict(matched_replay_ranks=16),
        )
        for idx, key in enumerate(("compiled", "batched")):
            data[key] = dict(
                job=q["jobs"][idx],
                first_clip_calls=idx,
                seconds_per_update=(4.125, 4.0)[idx],
                receiver=dict(warmup=dict(deliveries=320), timed=dict(deliveries=2880)),
            )
        self.assertIs(t.verify(q, data), q)
        for change in (
            dict(optimizer_smoke_job=9623),
            dict(background_delivery=False),
            dict(comparison=dict(matched_replay_ranks=8)),
        ):
            with self.assertRaises(ValueError):
                t.verify(q, data | change)
        data["batched"]["first_clip_calls"] = True
        with self.assertRaises(ValueError):
            t.verify(q, data)

    def test_influential_tail(self):
        x = pair()
        x[0][2][1] += 18
        report = t.summarize(x, [4.225, 4.0])
        first, second = report["omissions"]
        self.assertEqual(first["smallest_gain_after_omitting_from"], 251)
        self.assertEqual(first["min_saved_ms"], 125)
        self.assertEqual(second["windows"], 11)
        self.assertGreater(first["max_saved_ms"], 225)
        self.assertEqual(report["blocks"][-1]["first"], 386)

    def test_recheck(self):
        for crop, names in (
            (384, ("baseline", "candidate")),
            (384, ("sync", "receive")),
            (768, ("sync", "receive")),
            (768, ("stock", "packed")),
            (768, ("plain", "fused")),
            (768, ("unfused", "gated")),
            (768, ("control", "indexed")),
            (768, ("compiled", "batched")),
        ):
            q = dict(
                crop=crop,
                jobs=[12, 13],
                rank_seconds=pair(),
                **t.summarize(pair(), [4.125, 4]),
            )
            data = dict(crop=crop, world_size=8, timed_updates=180)
            data[names[0]] = dict(job=12, seconds_per_update=4.125)
            data[names[1]] = dict(job=13, seconds_per_update=4)
            self.assertIs(t.verify(q, data), q)
            with self.assertRaises(ValueError):
                t.verify(q | dict(jobs=[13, 12]), data)
            with self.assertRaises(ValueError):
                t.verify(q | dict(faster_blocks=11), data)
            with self.assertRaises(ValueError):
                t.verify(q | dict(extra=1), data)
            with self.assertRaises(ValueError):
                t.verify(q, data | dict(baseline=data[names[0]], sync=data[names[0]]))
            with self.assertRaises(ValueError):
                t.verify(q, data | {names[1]: data[names[0]]})

    def test_full_delivery_in_both_arms(self):
        for names in (t.ADDS, t.HEAD, t.JOINT):
            with self.subTest(names=names):
                self._both_arms(names)

    def test_independent_additions(self):
        from scripts.openbind.profiling.test_stack_seed_quality import example

        data = example()
        identity = dict(train_seed=43, parent_job=data["parent_job"])
        receipt = dict(
            **identity,
            crop=768,
            jobs=[data[name]["job"] for name in t.ADDS],
            rank_seconds=pair(),
            **t.summarize(pair(), [4.125, 4]),
        )
        data["original"]["seconds_per_update"] = 4.125
        data["fused"]["seconds_per_update"] = 4
        self.assertIs(t.verify(receipt, data), receipt)
        for change in (
            dict(parent_job=9699),
            dict(train_seed=42),
            dict(audit_job=8050),
            dict(reference_job=9310),
            dict(dispatch_reference=9701),
            dict(receiver_loop=False),
            dict(comparison=data["comparison"] | dict(matched_rank_heights=1599)),
            dict(comparison=data["comparison"] | dict(graphs_per_rank=True)),
            dict(original=data["original"] | dict(first_clip_calls=0)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                t.verify(receipt, data | change)
        with self.assertRaises(ValueError):
            t.verify({k: v for k, v in receipt.items() if k not in identity}, data)
        data["fused"]["coverage"]["fused"] -= 1
        with self.assertRaises(ValueError):
            t.verify(receipt, data)

    def test_seed43_index_counts(self):
        data = dict(
            train_seed=43,
            parent_job=9662,
            audit_job=9635,
            audit384_job=9634,
            dispatch_reference=9310,
            reference_job=9910,
            smoke_job=9721,
        )
        for i, role in enumerate(t.INDEX):
            data[role] = dict(
                job=9910 + i,
                first_index_calls=24 * i,
                first_batch_checks=12 * i,
                first_index_groups=12,
                first_index_completed=1,
                first_index_splits=24,
                timed_valid_tokens=820614,
                receiver=dict(warmup=dict(deliveries=160), timed=dict(deliveries=1440)),
            )
        self.assertEqual(t._seed(data, t.INDEX), dict(train_seed=43, parent_job=9662))
        for role in t.INDEX:
            for name in data[role]:
                if name.startswith(("first_index_", "first_batch_")):
                    row = data[role].copy()
                    old = row.pop(name)
                    for changed in (
                        row,
                        row | {name: float(old)},
                        row | {name: old + 1},
                    ):
                        with (
                            self.subTest(role=role, key=name),
                            self.assertRaises(ValueError),
                        ):
                            t._seed(data | {role: changed}, t.INDEX)

    def test_seed43_softmax(self):
        from scripts.openbind.profiling.test_stack_seed_quality import example

        data = example() | dict(
            parent_job=9662,
            smoke_job=9608,
            original_mode="ordered",
            fused_mode="softmax",
        )
        for role in t.ADDS:
            row = data[role]["coverage"]
            for key in ("original", "fused", "strided", "contiguous"):
                row.pop(key)
            trial = role == "fused"
            row.update(
                ordered=0 if trial else 76800,
                softmax=76800 if trial else 0,
                strided_launches=76800 if trial else 0,
                backwards=38400 if trial else 0,
            )
        self.assertEqual(t._seed(data, t.ADDS), dict(train_seed=43, parent_job=9662))
        for change in (
            dict(parent_job=9636),
            dict(smoke_job=9513),
            dict(original_mode="native"),
            dict(fused_mode="ordered"),
            dict(smoke_job=9608.0),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                t._seed(data | change, t.ADDS)
        for change in (dict(backwards=38399), dict(ordered=76800), dict(fused=0)):
            arm = data["fused"]
            changed = arm | dict(coverage=arm["coverage"] | change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                t._seed(data | dict(fused=changed), t.ADDS)

    def _both_arms(self, names):
        q = dict(
            crop=768,
            jobs=[9600, 9601],
            rank_seconds=pair(),
            **t.summarize(pair(), [4.125, 4]),
        )
        data = dict(crop=768, world_size=8, updates=200, timed_updates=180)
        for i, name in enumerate(names):
            data[name] = dict(
                job=q["jobs"][i],
                seconds_per_update=(4.125, 4)[i],
                coverage=dict(ranks=8, updates=200, rank_updates=1600),
                receiver=dict(warmup=dict(deliveries=160), timed=dict(deliveries=1440)),
            )
        self.assertIs(t.verify(q, data), q)
        for key in names:
            for field in ("coverage", "receiver", "warmup", "timed", "updates"):
                altered = deepcopy(data)
                arm = altered[key]
                if field == "updates":
                    arm["coverage"]["rank_updates"] -= 1
                elif field in ("warmup", "timed"):
                    arm["receiver"][field]["deliveries"] -= 1
                else:
                    del arm[field]
                with self.subTest(key=key, field=field), self.assertRaises(ValueError):
                    t.verify(q, altered)
        for change in (
            dict(updates=180),
            dict(timed_updates=200),
            dict(plain=data["original"]),
            {names[0]: data[names[1]], names[1]: data[names[0]]},
        ):
            with self.assertRaises(ValueError):
                t.verify(q, data | change)

    def test_zip_routes_in_role_order(self):
        from scripts.openbind.profiling import zip_index, zip_receive, zip_suffix

        for reader, flags in (
            (zip_receive, dict(receiver_pair_384=True, receiver_first=True)),
            (zip_index, dict(index_pair_384=True)),
            (
                zip_index,
                dict(index_pair_384=True, index_receiver_384=True, index_first=True),
            ),
            (zip_suffix, dict(suffix_pair_384=True, suffix_receiver_384=True)),
        ):
            read, names, routes = t._reader(dict(crop=384, **flags))
            self.assertIs(read, reader.extract)
            if reader is zip_receive:
                self.assertEqual(names, ("sync", "receive"))
                self.assertEqual(routes, [("candidate", k) for k in reader.KEYS])
            else:
                self.assertEqual(names, ("baseline", "candidate"))
                self.assertEqual(routes, [(s, "clean-1") for s in names])

    def test_depth_control_second(self):
        from scripts.openbind.profiling import zip16_depth as depth

        fields = dict(zip16_depth_pair=True, zip16_bounded=True, crop=384)
        read, names, routes = t._reader(dict(**fields, zip16_depths=[16, 12]))
        self.assertIs(read, depth.extract)
        self.assertEqual(names, ("depth12", "depth16"))
        self.assertEqual(routes, [("candidate", depth.KEY), ("baseline", depth.KEY)])
        blocks = [[row * 2 for row in arm] for arm in pair()]
        receipt = dict(
            crop=384,
            jobs=[9601, 9600],
            rank_seconds=blocks,
            **t.summarize(blocks, [4.125, 4.0], world=16),
        )
        data = dict(
            **fields,
            nodes=2,
            per_node=8,
            world_size=16,
            depth_order=[16, 12],
            reference_job=9516,
            cpu_job=9548,
            updates=200,
            matched_samples=3200,
            timed_updates=180,
        )
        for d, job, t_sec in [(12, 9601, 4.125), (16, 9600, 4.0)]:
            data[f"depth{d}"] = dict(
                depth=d,
                job=job,
                seconds_per_update=t_sec,
                receiver=dict(warmup=dict(deliveries=320), timed=dict(deliveries=2880)),
            )
        self.assertIs(t.verify(receipt, data), receipt)
        for change in [
            dict(depth_order=[12, 16]),
            dict(reference_job=9392),
            dict(depth16=data["depth12"]),
            dict(depth12=data["depth12"] | dict(job=9599)),
        ]:
            with self.assertRaises(ValueError):
                t.verify(receipt, data | change)
        data["depth16"]["receiver"]["timed"]["deliveries"] -= 1
        with self.assertRaises(ValueError):
            t.verify(receipt, data)

    def test_compiled_readers_and_standalone_stream(self):
        from scripts.openbind.profiling import (
            gate_pair,
            receiver_pair,
            rerun,
            residual_pair,
            stack_adds_pair,
            stack_head_pair,
            stack_index_pair,
            stack_joint_pair,
            stack_optimizer_pair,
            stack_seed_pair,
            tpf_slot_pair,
        )

        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "stream.py"
            script.write_bytes(
                subprocess.check_output(
                    [sys.executable, "-B", t.__file__, "--emit-reader"]
                )
            )
            streamed = runpy.run_path(str(script))["_reader"]
        for case, reader, keys in (
            ("receiver-pair", receiver_pair, receiver_pair.KEYS),
            ("bmm-pair", receiver_pair, rerun.BMM_KEYS),
            ("gate-pair", gate_pair, rerun.GATE_KEYS),
            ("residual-pair", residual_pair, rerun.RESIDUAL_KEYS),
            ("stack-index-pair", stack_index_pair, stack_index_pair.KEYS),
            ("stack-optimizer-pair", stack_optimizer_pair, stack_optimizer_pair.KEYS),
            ("stack-adds-pair", stack_adds_pair, stack_adds_pair.KEYS),
            ("stack-adds-pair", stack_seed_pair, stack_seed_pair.KEYS),
            ("stack-head-pair", stack_head_pair, stack_head_pair.KEYS),
            ("tpf-slot-pair", tpf_slot_pair, tpf_slot_pair.KEYS),
            ("stack-joint-pair", stack_joint_pair, stack_joint_pair.KEYS),
        ):
            sides = (
                ("baseline", "candidate")
                if reader in (stack_index_pair, stack_optimizer_pair)
                else ("candidate", "candidate")
            )
            routes = list(zip(sides, keys, strict=True))
            plan = dict(crop=768, case=case, jobs=[[*r, "off"] for r in routes])
            if reader is stack_seed_pair:
                plan.update(train_seed=43, seed_receipt_sha256="a" * 64)
                with self.assertRaises(ValueError):
                    t._reader(plan | dict(train_seed=42))
            self.assertEqual(t._reader(plan), (reader.extract, t.STACK[case], routes))
            read, names, selected = streamed(plan)
            self.assertEqual((names, selected), (t.STACK[case], routes))
            if reader in (
                stack_index_pair,
                stack_optimizer_pair,
                stack_adds_pair,
                stack_seed_pair,
                stack_head_pair,
                stack_joint_pair,
                tpf_slot_pair,
            ):
                self.assertIs(read, reader.extract)
            else:
                self.assertIn("_" + reader.__name__.split(".")[-1], read.__qualname__)

        with self.assertRaises(ValueError):
            t._reader(dict(crop=768, case="candidate-smoke"))

    def test_trial_first_optimizer(self):
        from scripts.openbind.profiling import index_optimizer_seed as independent
        from scripts.openbind.profiling import stack_optimizer_pair as reader

        plan = dict(
            crop=768,
            case="stack-optimizer-pair",
            jobs=independent.ORDER,
            **independent.SCHEDULE,
        )
        roles = ("compiled", "batched")
        routes = list(zip(reader.SIDES, reader.KEYS, strict=True))
        self.assertEqual(t._reader(plan), (reader.extract, roles, routes))
        for change in (
            dict(train_seed=42),
            dict(train_seed=43.0),
            dict(parent_job=8529),
            dict(audit_job=9634),
            dict(audit384_job=9635),
            dict(seed_receipt_sha256=""),
            dict(jobs=plan["jobs"][::-1]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                t._reader(plan | change)
        with self.assertRaises(ValueError):
            t._reader(dict(crop=768, case="stack-optimizer-pair", jobs=plan["jobs"]))

    def test_independent_optimizer_blocks(self):
        from unittest.mock import patch

        from scripts.openbind.profiling.test_index_optimizer_check import fixture

        data, blocks = fixture((12002, 12001))
        provenance = dict(train_seed=43, parent_job=9662, audit_job=9635)
        blocks.update(provenance)
        data.update(
            **provenance,
            audit384_job=9634,
            trial_first=True,
            reference_job=12002,
            dispatch_reference=9310,
        )
        a, b = data["compiled"], data["batched"]
        for arm in (a, b):
            arm.update(
                first_index_calls=24,
                first_index_groups=12,
                first_batch_checks=12,
                first_index_splits=24,
                first_index_completed=1,
                timed_valid_tokens=820614,
            )
        self.assertIs(t.verify(blocks, data), blocks)
        for target, change in (
            (data, dict(reference_job=9310)),
            (data, dict(train_seed=42)),
            (data, dict(optimizer_smoke_job=9968)),
            (data, dict(trial_first=False)),
            (data["comparison"], dict(matched_rank_heights=1599)),
            (a, dict(first_index_calls=8)),
            (a, dict(first_clip_calls=False)),
            (b, dict(first_batch_checks=4)),
            (b, dict(first_index_splits=24.0)),
            (b, dict(timed_valid_tokens=810930)),
            (a["coverage"], dict(fused=0)),
            (b["receiver"]["timed"], dict(deliveries=1439)),
            (blocks, dict(audit_job=9634)),
            (blocks, dict(jobs=[12001, 12002])),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                t.verify(blocks, data)
        # Swapping both ledgers and job fields must still fail the order guard.
        blocks["jobs"].reverse()
        a["job"], b["job"] = blocks["jobs"]
        data["reference_job"] = a["job"]
        with self.assertRaises(ValueError):
            t.verify(blocks, data)

    def test_trial_first_indexing(self):
        from unittest.mock import patch

        from scripts.openbind.profiling import stack_index_pair as indexed

        routes = [(indexed.side(key), key) for key in indexed.KEYS]
        jobs = [[*route, "off"] for route in reversed(routes)]
        plan = dict(crop=768, case="stack-index-pair", train_seed=42, jobs=jobs)
        with self.assertRaises(ValueError):
            t._reader(plan)
        with patch.object(indexed, "fields", return_value=dict(jobs=jobs)):
            self.assertEqual(t._reader(plan), (indexed.extract, t.INDEX, routes))
            for bad in (
                dict(train_seed=42.0),
                dict(train_seed=43),
                dict(seed_receipt_sha256="a" * 64),
                dict(jobs=jobs[:1] * 2),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    t._reader(plan | bad)

    def test_trial_first_joint_timing(self):
        from scripts.openbind.profiling import stack_joint_pair as dual

        routes = [("candidate", k) for k in dual.KEYS]
        plan = dict(
            crop=768,
            case="stack-joint-pair",
            joint_smoke_job=9799,
            train_seed=42,
            jobs=[[*route, "off"] for route in reversed(routes)],
        )
        self.assertEqual(t._reader(plan), (dual.extract, t.JOINT, routes))
        for bad in (
            dict(train_seed=43),
            dict(seed_receipt_sha256="a" * 64),
            dict(joint_smoke_job=9799.0),
            dict(jobs=plan["jobs"][::-1]),
        ):
            with self.assertRaises(ValueError):
                t._reader(plan | bad)

    def test_dual_control_first(self):
        from scripts.openbind.profiling import stack_dual_seed_pair as dual
        from scripts.openbind.profiling.test_tpf_dual_seed import fixture

        routes = [("candidate", k) for k in dual.KEYS]
        plan = dict(
            crop=768,
            case="stack-joint-pair",
            joint_smoke_job=9799,
            train_seed=43,
            seed_receipt_sha256=dual.DIGEST,
            parent_job=9662,
            jobs=[[*route, "off"] for route in routes],
        )
        self.assertEqual(t._reader(plan), (dual.extract, t.JOINT, routes))
        for bad in (
            dict(train_seed=42),
            dict(parent_job=8051),
            dict(seed_receipt_sha256="a" * 64),
            dict(joint_smoke_job=9799.0),
            dict(jobs=plan["jobs"][::-1]),
        ):
            with self.assertRaises(ValueError):
                t._reader(plan | bad)
        self.assertEqual(
            t._seed(fixture(), t.JOINT), dict(train_seed=43, parent_job=9662)
        )
        for role, key in (
            ("tiles", "attention_joint_forward"),
            ("tiles", "multiplication_backward"),
            ("original", "custom_hooks"),
        ):
            row = fixture()
            row[role]["coverage"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                t._seed(row, t.JOINT)

    def test_corrupt_or_incomplete(self):
        for value in (0, True, 90, float("inf"), float("nan")):
            x = pair()
            x[0][0][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                t.summarize(x, [4.125, 4])
        for remove in (
            lambda x: x.pop(),
            lambda x: x[1].pop(),
            lambda x: x[0][1].pop(),
        ):
            x = pair()
            remove(x)
            with self.assertRaises(ValueError):
                t.summarize(x, [4.125, 4])
