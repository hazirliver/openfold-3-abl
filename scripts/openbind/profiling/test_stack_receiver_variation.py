"""Exercise matched gradients, clip overlap, emitted reader and the archive gate."""

import copy
import json
import os
import shutil
import subprocess
import sys
import unittest
from functools import partial
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import stack_index_pair
from scripts.openbind.profiling import stack_receiver_variation as variation
from scripts.openbind.profiling import test_stack_head_pair as head
from scripts.openbind.profiling import test_stack_index_pair as index
from scripts.openbind.profiling import test_stack_joint_pair as joint
from scripts.openbind.profiling import test_stack_power_repeat as fixture
from scripts.openbind.profiling.stack_adds_pair_prepare import adapt_head
from scripts.openbind.profiling.test_graph_depth import replaced, write


def data(norms, losses=()):
    batches = {
        s: [dict(grad_norm=1.0, components=dict(loss=2.0)) for _ in range(8)]
        for s in variation.STEPS
    }
    for i, v in enumerate(norms):
        batches[201][i]["grad_norm"] = v
    for i, v in enumerate(losses):
        batches[201][i]["components"]["loss"] = v
    means = {
        k: fmean(r["components"]["loss"] for r in batch) for k, batch in batches.items()
    }
    return {}, batches, means, variation.STEPS[20:], dict.fromkeys(variation.STEPS, 0.1)


class NumericTest(unittest.TestCase):
    def test_threshold_position_and_peak(self):
        samples = {
            9358: data([1, 13]),
            9390: data([1, 12]),
            9490: data([1, 1, 1, 12]),
            9491: data([1, 1, 12]),
            9518: data([10, 12, 1, 1, 12]),
            9519: data([40, 11, 12, 1, 10], [3, 1]),
        }
        power = variation.power.read(
            variation.ROOT / "stack-compile-768-power-repeat.json"
        )
        report = variation.summarize({r["job"]: r for r in power["runs"]}, samples)
        self.assertEqual(len(report["pairs"]), 15)
        p = report["pairs"][-1]
        self.assertEqual(p["both_clipped"], 1)
        self.assertEqual(p["clip_disagreements"], 3)
        self.assertEqual(p["shared_unclipped"], 1596)
        self.assertEqual(p["mean_abs_mean_loss_delta"], 0)
        self.assertEqual(p["mean_abs_rank_loss_delta"], 2 / 1600)
        self.assertEqual(p["mean_abs_rank_preclip_delta"], 44 / 1600)
        self.assertEqual(p["mean_abs_rank_capped_delta"], 9 / 1600)
        (screen,) = report["screens"]
        recurrence = screen["recurrence"]
        self.assertEqual(recurrence["standard"]["support"], [2, 0, 1, 0])
        self.assertEqual(recurrence["batched"]["support"], [1, 2, 0])
        self.assertEqual(
            recurrence["any_control"],
            dict(seen=2, support=[1, 1, 0, 1, 0, 0], at_peak=0),
        )
        peak = screen["peak"]
        self.assertEqual(peak["mean_preclip_delta"]["contribution"], 30 / 1600)
        self.assertEqual(peak["mean_preclip_delta"]["without"], 8 / 1599)
        self.assertEqual(peak["mean_capped_norm_delta"]["contribution"], 0)
        self.assertEqual(peak["mean_loss_delta"]["without"], -1 / 1599)
        distance = screen["distances"]["standard"]
        self.assertEqual(distance["pairs"], 3)
        self.assertEqual(distance["exceeds"]["max_abs_rank_preclip_delta"], 1)
        self.assertEqual(distance["exceeds"]["mean_abs_mean_loss_delta"], 0)
        self.assertEqual(screen["distances"]["batched"]["pairs"], 1)
        variation._check_screen(
            screen, report["pairs"], {r["job"]: r for r in report["runs"]}, 9518, 9519
        )

    def test_rank_eligibility(self):
        for change in (
            lambda d: d[1][201].pop(),
            lambda d: d[1][201][0].update(grad_norm=float("nan")),
            lambda d: d[1][201][0].update(grad_norm=-1),
            lambda d: d[2].update({201: 5}),
            lambda d: d[4].pop(400),
        ):
            draw = data([])
            change(draw)
            with self.assertRaises(ValueError):
                variation._draws(draw)

    def test_head_rare_peak_and_loss(self):
        verified = {
            s.job: dict(
                job=s.job,
                group=s.group,
                **dict.fromkeys(variation.power.ARM, 1),
                power=dict(samples=8, full_near_limit=2, mean_counter_w=500.0),
            )
            for s in variation.HEAD_RUNS
        }
        samples = {j: data([1, 11]) for j in verified}
        samples[9544] = data([54, 11], [4, 1])
        report = variation.summarize(verified, samples, head=True)
        (screen,) = report["screens"]
        self.assertEqual(screen["distances"]["standard"]["pairs"], 10)
        self.assertEqual(
            screen["recurrence"]["standard"],
            dict(seen=1, support=[1, 0, 0, 0, 0, 1], at_peak=0),
        )
        p = report["pairs"][-1]
        self.assertEqual(p["mean_abs_rank_preclip_delta"], 53 / 1600)
        self.assertEqual(p["mean_abs_rank_capped_delta"], 9 / 1600)
        self.assertEqual(p["mean_abs_rank_loss_delta"], 3 / 1600)
        self.assertEqual(p["mean_abs_mean_loss_delta"], 1 / 1600)
        self.assertEqual(p["mean_abs_unclipped_loss_delta"], 0)
        self.assertEqual(screen["peak"]["mean_preclip_delta"]["without"], 0)
        self.assertEqual(screen["peak"]["mean_loss_delta"]["contribution"], 2 / 1600)
        variation._check_screen(
            screen,
            report["pairs"],
            {r["job"]: r for r in report["runs"]},
            9543,
            9544,
            report["controls"],
        )


class StageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A separate class owns its private temporary stage and cleanup.
        class Private(fixture.PowerRepeatTest):
            pass

        cls.addClassCleanup(Private.doClassCleanups)
        Private.setUpClass()
        stage = cls.stage = Private.stage
        root = cls.root = Private.receipts
        write(root / "stack-compile-768-power-repeat.json", Private.report)
        args = [sys.executable, "-BS", "-m", variation.__name__, "--emit"]
        source = subprocess.check_output(args, text=True)
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            input=source,
            capture_output=True,
            text=True,
            cwd=stage,
            env=dict(os.environ, PYTHONPATH="profiling/repeat-YYSOKNYM/candidate/src"),
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.result = json.loads(result.stdout)
        arms = {}
        for spec in variation.power.RUNS:
            campaign = stage / "profiling" / ("repeat-" + spec.campaign)
            run = campaign / spec.side / "runs" / f"compare-turbo-768-{spec.job}"
            dataset = fixture.compare_runs.load_run(run)
            path = root / (spec.source + "-pair.json")
            receipt = variation.power.read(path)
            row = receipt[spec.role]
            row.update(variation.receiver_pair.tails(dataset))
            for key in ("all_updates_seconds", "p95_max_rank_seconds"):
                row[key] = dataset[0][key]
            arms[spec.job] = (row, dataset, "same", list(range(8)))
            if spec.job in (9491, 9519):
                receipt["comparison"] = stack_index_pair._comparison(
                    arms[spec.job - 1], arms[spec.job]
                )
            write(path, receipt)
        write(
            root / "stack-variation-768-9422.json",
            dict(locations=[dict(above_clip=[9358, 9390])]),
        )
        write(root / "stack-variation-768-receiver.json", cls.result)
        cls.prepare_loop()
        cls.prepare_head()
        cls.prepare_joint()

    @classmethod
    def command(cls, source, *args, campaign="AoONs8T5"):
        return subprocess.run(
            [sys.executable, "-BS", "-", *args],
            input=source,
            capture_output=True,
            text=True,
            cwd=cls.stage,
            env=dict(
                os.environ, PYTHONPATH=f"profiling/repeat-{campaign}/candidate/src"
            ),
        )

    @classmethod
    def prepare_loop(cls):
        stage = cls.stage
        ref = stage / fixture.rerun.PHASE_PROBE_REFERENCE
        base = ref.parents[2]
        key = "candidate-1"
        reference = cls.reference = (
            fixture.compare_runs.attempt(base, "candidate", key),
            ref,
            base / "observations" / key,
        )
        fixture.additions.smoke(stage)
        campaign = cls.adds = stage / "profiling/repeat-AoONs8T5"
        plan = fixture.additions.prepare(
            campaign, receiver_pair=True, receiver_loop=True
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        fixture.prepare_adds(campaign, plan)
        (campaign / "candidate/plan").mkdir()
        (campaign / "submission").mkdir()
        (campaign / "submission/ids").write_text(
            "candidate candidate-adds-original 9588\n"
            "candidate candidate-adds-fused 9589\n"
        )
        for spec in variation.LOOP_RUNS:
            root = stage / "profiling" / ("repeat-" + spec.campaign)
            if root == campaign:
                arm = partial(fixture.additions.arm, loop=True)
                with patch.object(fixture.additions, "arm", arm):
                    fixture._arm(root, spec, reference)
            attempt = fixture.compare_runs.attempt(root, spec.side, spec.key)
            (attempt / "node").write_text(
                "worker-10" if spec.group == 1 else "worker-6"
            )
        extract = """from scripts.openbind.profiling import stack_adds_pair as pair
print(pair.json.dumps(pair.extract(pair.Path("profiling/repeat-AoONs8T5"),9588,9589)))
"""
        raw = cls.command(extract)
        if raw.returncode:
            raise AssertionError(raw.stderr)
        write(cls.root / "stack-loop-adds-768-pair.json", json.loads(raw.stdout))
        args = [
            sys.executable,
            "-BS",
            "-m",
            variation.__name__,
            "--emit",
            "--receiver-loop",
        ]
        cls.source = subprocess.check_output(args, text=True)
        result = cls.command(cls.source)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.loop = json.loads(result.stdout)

    @classmethod
    def prepare_head(cls):
        stage = cls.stage
        root = cls.projection = stage / "profiling/repeat-SW3UlWB1"
        head.smoke(stage)
        plan = head.prepare(root, receiver_pair=True)
        plan.update(nodes=1, per_node=8, train_seed=42)
        adapt_head(root, plan)
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "candidate candidate-head-original 9543\n"
            "candidate candidate-head-direct 9544\n"
        )
        other = stage / "profiling/repeat-4CI8dLJQ"
        index.adapt(other, index.prepare(other))
        for side in ("baseline", "candidate"):
            (other / side / "plan").mkdir()
        (other / "submission").mkdir()
        (other / "submission/ids").write_text(
            "baseline candidate-control 9459\ncandidate candidate-index 9460\n"
        )
        # Use the exact recycle schedule in all archived and synthetic runs.
        # This affects draw hashes only, never the pre-existing power or tails.
        for run in (stage / "profiling").glob("repeat-*/*/runs/compare-turbo-768-*"):
            if (run / "summary.json").is_file():
                head.stamp(run)
        for spec in variation.HEAD_RUNS:
            path = stage / "profiling" / ("repeat-" + spec.campaign)
            if path == root:
                with patch.object(fixture.additions, "arm", head.arm):
                    fixture._arm(root, spec, cls.reference)
            if path == other:

                def index_arm(*args, loop):
                    return index.arm(*args)

                with patch.object(fixture, "make_arm", index_arm):
                    fixture._arm(path, spec, cls.reference)
            attempt = fixture.compare_runs.attempt(path, spec.side, spec.key)
            (attempt / "node").write_text(
                {1: "worker-10", 2: "worker-6", 3: "worker-4"}[spec.group]
            )
        raw = cls.command(
            """from scripts.openbind.profiling import stack_head_pair as pair
print(pair.json.dumps(pair.extract(pair.Path("profiling/repeat-SW3UlWB1"),9543,9544)))
""",
            campaign="SW3UlWB1",
        )
        if raw.returncode:
            raise AssertionError(raw.stderr)
        write(cls.root / "stack-head-768-pair.json", json.loads(raw.stdout))
        # Only the control from 9459 participates. Build its archived fields
        # from this synthetic run, leaving unrelated role counters untouched.
        spec = variation.HEAD_RUNS[1]
        original = variation.power.read(variation.ROOT / "group-index-768-pair.json")
        row, draws, _ = variation.power._run(other, spec, {})
        original["control"].update(row, **variation.receiver_pair.tails(draws))
        write(cls.root / "group-index-768-pair.json", original)
        cls.head_source = subprocess.check_output(
            [sys.executable, "-BS", "-m", variation.__name__, "--emit", "--head"],
            text=True,
        )
        result = cls.command(cls.head_source, campaign="SW3UlWB1")
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.head_report = json.loads(result.stdout)

    @classmethod
    def prepare_joint(cls):
        write(cls.root / "stack-variation-768-head.json", cls.head_report)
        root = cls.tiles = cls.stage / "profiling/repeat-zFI9jDEl"
        joint.upstream(cls.stage)
        plan = joint.prepare(root, receiver_pair=True)
        plan.update(nodes=1, per_node=8, train_seed=42)
        joint.pair.adapt(root, plan)
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "candidate candidate-joint-original 9573\n"
            "candidate candidate-joint-tiles 9574\n"
        )
        # Stand in for the two job scripts without invoking a launcher.
        dry = root / "candidate/template"
        (dry / "tools").mkdir(parents=True)
        for name in (joint.pair.ENTRY, "tpf_joint_timing.py"):
            shutil.copyfile(fixture.rerun.HERE / name, dry / "tools" / name)
        (dry / "job").write_text(
            'source "$ATTEMPT/tools/prebuild.sh"\n'
            f"exec python scripts/openbind/profiling/{joint.pair.ENTRY}\n"
        )
        for spec in variation.JOINT_RUNS[-2:]:
            (root / "candidate/plan" / spec.key).write_text(str(dry))
            with patch.object(fixture.additions, "arm", joint.arm):
                fixture._arm(root, spec, cls.reference)
            folder = fixture.compare_runs.attempt(root, spec.side, spec.key)
            (folder / "node").write_text("worker-9")
        raw = cls.command(
            """from scripts.openbind.profiling import stack_joint_pair as pair
print(pair.json.dumps(pair.extract(pair.Path("profiling/repeat-zFI9jDEl"),9573,9574)))
""",
            campaign="zFI9jDEl",
        )
        if raw.returncode:
            raise AssertionError(raw.stderr)
        write(cls.root / "stack-joint-768-pair.json", json.loads(raw.stdout))
        cls.joint_source = subprocess.check_output(
            [sys.executable, "-BS", "-m", variation.__name__, "--emit", "--joint"],
            text=True,
        )
        result = cls.command(cls.joint_source, campaign="zFI9jDEl")
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.joint_report = json.loads(result.stdout)

    def test_joint_profile_and_prior_distances(self):
        row = self.joint_report
        self.assertIs(variation.validate(row, self.root, joint=True), row)
        self.assertIs(row["joint"], True)
        self.assertEqual(
            row["controls"], {"standard": [9358, 9459, 9490, 9518, 9543, 9573]}
        )
        self.assertEqual([r["group"] for r in row["runs"]], [1, 1, 2, 1, 3, 4, 4])
        self.assertEqual(len(row["pairs"]), 21)
        (screen,) = row["screens"]
        self.assertEqual((screen["control"], screen["trial"]), (9573, 9574))
        self.assertEqual(screen["distances"]["standard"]["pairs"], 15)
        self.assertEqual(len(screen["recurrence"]["standard"]["support"]), 7)
        self.assertNotRegex(
            json.dumps(row), r'private|repeat-|sha256|"rank"|"step"|worker-|device'
        )
        for flags in (
            {},
            {"head": True},
            {"joint": True, "head": True},
            {"receiver_loop": True, "joint": True},
        ):
            with self.assertRaises(ValueError):
                variation.validate(row, self.root, **flags)
        for change in (
            lambda r: r.update(joint=1),
            lambda r: r["controls"]["standard"].append(9544),
            lambda r: r["pairs"][1].update(mean_abs_rank_loss_delta=0.1),
            lambda r: r["runs"][5].update(group=3),
            lambda r: r["screens"][0]["distances"]["standard"].update(pairs=10),
        ):
            tampered = copy.deepcopy(row)
            change(tampered)
            with self.assertRaises(ValueError):
                variation.validate(tampered, self.root, joint=True)

    def test_joint_coverage_and_historical_control(self):
        for before, after in (
            ('"joint_forward": 571584', '"joint_forward": 0'),
            ('"joint_backward": 0', '"joint_backward": 166400'),
            ('"stock16_forward": 87936', '"stock16_forward": 0'),
            ('"job": 9574', '"job": 9573'),
            ('"smoke_job": 9571', '"smoke_job": 9530'),
        ):
            with (
                self.subTest(before=before),
                replaced(self.root / "stack-joint-768-pair.json", before, after),
                self.assertRaises(ValueError),
            ):
                variation.validate(self.joint_report, self.root, joint=True)
        control = fixture.compare_runs.attempt(
            self.projection, "candidate", "candidate-head-original"
        )
        for path, before, after in (
            (control / "rank-0/head-counts.json", '"direct": 0', '"direct": 1'),
            (self.tiles / "submission/ids", "9573", "9574"),
            (
                self.tiles
                / "candidate/runs/compare-turbo-768-9574"
                / "replay/epoch-00002/rank-00007.pt",
                "state-7",
                "changed",
            ),
        ):
            with replaced(path, before, after):
                result = self.command(self.joint_source, campaign="zFI9jDEl")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_head_report_and_historical_comparisons(self):
        row = self.head_report
        self.assertIs(variation.validate(row, self.root, head=True), row)
        self.assertIs(row["head"], True)
        self.assertEqual(row["controls"], {"standard": [9358, 9459, 9490, 9518, 9543]})
        self.assertEqual([r["group"] for r in row["runs"]], [1, 1, 2, 1, 3, 3])
        self.assertEqual(len(row["pairs"]), 15)
        self.assertEqual(row["screens"][0]["distances"]["standard"]["pairs"], 10)
        self.assertNotRegex(
            json.dumps(row), r'private|repeat-|sha256|"rank"|"step"|worker-|device'
        )
        for flags in (
            {},
            {"receiver_loop": True},
            {"receiver_loop": True, "head": True},
        ):
            with self.assertRaises(ValueError):
                variation.validate(row, self.root, **flags)
        for change in (
            lambda r: r.update(head=1),
            lambda r: r["controls"]["standard"].append(9390),
            lambda r: r["pairs"][1].update(mean_abs_rank_loss_delta=0.1),
            lambda r: r["runs"][4].update(group=1),
            lambda r: r["screens"][0]["distances"]["standard"].update(pairs=9),
        ):
            tampered = copy.deepcopy(row)
            change(tampered)
            with self.assertRaises(ValueError):
                variation.validate(tampered, self.root, head=True)

    def test_head_archive_tampering_and_replay(self):
        for name, before, after in (
            ("stack-head-768-pair.json", '"direct": 571584', '"direct": 0'),
            ("stack-head-768-pair.json", '"smoke_job": 9530', '"smoke_job": 9513'),
            (
                "group-index-768-pair.json",
                '"first_index_calls": 0',
                '"first_index_calls": 8',
            ),
        ):
            with (
                replaced(self.root / name, before, after),
                self.assertRaises(ValueError),
            ):
                variation.validate(self.head_report, self.root, head=True)
        path = (
            self.projection
            / "candidate/runs/compare-turbo-768-9544/replay/epoch-00002/rank-00007.pt"
        )
        with replaced(path, "state-7", "changed"):
            result = self.command(self.head_source, campaign="SW3UlWB1")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_loop_output_and_archive(self):
        self.assertIs(
            variation.validate(self.loop, self.root, receiver_loop=True), self.loop
        )
        self.assertIs(self.loop["receiver_loop"], True)
        self.assertEqual(
            [r["job"] for r in self.loop["runs"]], [9390, 9491, 9588, 9589]
        )
        self.assertEqual([r["group"] for r in self.loop["runs"]], [1, 2, 1, 1])
        self.assertEqual(len(self.loop["pairs"]), 6)
        self.assertEqual(self.loop["controls"], {"batched": [9390, 9491, 9588]})
        (screen,) = self.loop["screens"]
        self.assertEqual((screen["control"], screen["trial"]), (9588, 9589))
        self.assertEqual(screen["distances"]["batched"]["pairs"], 3)
        self.assertEqual(set(screen["recurrence"]), {"batched"})
        self.assertNotRegex(
            json.dumps(self.loop),
            r'private|repeat-|sha256|"rank"|"step"|worker-|device',
        )
        with self.assertRaises(ValueError):
            variation.validate(self.loop, self.root)
        with self.assertRaises(ValueError):
            variation.validate(self.result, self.root, receiver_loop=True)

    def test_loop_provenance(self):
        path = self.root / "stack-loop-adds-768-pair.json"
        for before, after in (
            ('"receiver_loop": true', '"receiver_loop": false'),
            ('"first_clip_calls": 1', '"first_clip_calls": true'),
            ('"fused": 76800', '"fused": 0'),
            ('"matched_replay_ranks": 8', '"matched_replay_ranks": 0'),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                variation.validate(self.loop, self.root, receiver_loop=True)
        for change in (
            lambda r: r.update(receiver_loop=1),
            lambda r: r["pairs"][0].update(mean_abs_rank_loss_delta=0.01),
            lambda r: r["runs"][2].update(group=2),
            lambda r: r["screens"][0]["distances"]["batched"].update(pairs=2),
        ):
            altered = copy.deepcopy(self.loop)
            change(altered)
            with self.assertRaises(ValueError):
                variation.validate(altered, self.root, receiver_loop=True)

    def test_all_four_require_batched_clip_and_same_trial_replay(self):
        for spec in variation.LOOP_RUNS:
            root = self.stage / "profiling" / ("repeat-" + spec.campaign)
            run = root / spec.side / "runs" / f"compare-turbo-768-{spec.job}"
            path = run / "dispatch.json"
            calls = variation.power.read(path)
            calls[fixture.rerun.CLIP_CALL] = 0
            with (
                self.subTest(job=spec.job),
                replaced(path, path.read_text(), json.dumps(calls)),
            ):
                result = self.command(self.source)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
        path = (
            self.adds
            / "candidate/runs/compare-turbo-768-9589/replay/epoch-00002/rank-00007.pt"
        )
        with replaced(path, "state-7", "different"):
            self.assertNotEqual(self.command(self.source).returncode, 0)

    def test_stream_and_archive(self):
        self.assertIs(variation.validate(self.result, self.root), self.result)
        self.assertEqual(len(self.result["runs"]), 6)
        self.assertEqual(len(self.result["pairs"]), 15)
        self.assertNotRegex(
            json.dumps(self.result),
            r'private|repeat-|sha256|"rank"|"step"|worker-|device',
        )

    def test_detect_drift(self):
        for change in (
            lambda r: r["runs"][0]["loss"].update(mean=42),
            lambda r: r["runs"][1].update(mean_counter_w=1),
            lambda r: r["pairs"].pop(),
            lambda r: r["pairs"][0].update(both_clipped=0),
            lambda r: r["pairs"][-1].update(max_abs_rank_preclip_delta=12),
            lambda r: r["screens"][0]["peak"]["mean_loss_delta"].update(without=0.1),
            lambda r: r["screens"][0]["recurrence"]["standard"].update(at_peak=True),
            lambda r: r["screens"][0]["distances"]["batched"].update(extra=1),
            lambda r: r.update(raw="private"),
        ):
            report = copy.deepcopy(self.result)
            change(report)
            with self.assertRaises(ValueError):
                variation.validate(report, self.root)


if __name__ == "__main__":
    unittest.main()
