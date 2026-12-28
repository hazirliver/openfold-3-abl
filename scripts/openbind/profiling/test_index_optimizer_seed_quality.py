"""Rehearse the seed-43 checkpoint panel with a local scheduler and fake scores."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import index_optimizer_seed_quality as panel
from scripts.openbind.profiling import test_index_batch_quality as rehearsal
from scripts.openbind.profiling import test_index_optimizer_seed_check as timing
from scripts.openbind.profiling import test_index_optimizer_seed_stage as training
from scripts.openbind.profiling.test_graph_depth import replaced, write

JOB = "12520"


class RegisteredPair(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        with patch.object(timing, "JOBS", panel.JOBS):
            self.report, _ = timing.fixture()

    def test_dry(self):
        out = panel.stage(self.root, panel.CAMPAIGN, self.report)
        script = self.root / panel.SCRIPT
        text = script.read_text()
        self.assertIn("10042/10041, 1 H100, 10 evaluations", out)
        for pin in (
            out.split()[-1],
            panel.launch.PLAN,
            panel.first.pair.index.live.CORE,
            panel.first.pair.smoke.CORE,
            panel.audit._hash(self.report, canonical=True),
            "parent-cueq-384-9662",
            r"candidate candidate-batched 10041\nbaseline candidate-compiled 10042",
            "pair.extract(root, 10042, 10041)",
            "9634 9635 9662 9721 9968 10011",
        ):
            self.assertIn(pin, text)
        for pin in (
            panel.first.pair.PLAN,
            panel.first.pair.HELPERS,
            panel.first.pair.WORKER,
            panel.first.pair.REPORT,
            "parent-cueq-384-8051",
        ):
            self.assertNotIn(pin, text)
        batch = script.with_suffix(".sbatch").read_text()
        for flag in (
            "--time=00:39:00",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--cpus-per-task=8",
            "--mem=96G",
            "OF3_AUDIT_RANKS=8",
            'PYTHONPATH="$root/baseline/src"',
        ):
            self.assertIn(flag, batch)
        for path, before, after in (
            (self.root / "timing.json", '"train_seed": 43', '"train_seed": 42'),
            (script.with_suffix(".py"), "LAST=max(JOBS)", "LAST=JOBS[-1]"),
            (script.with_suffix(".sbatch"), "00:39:00", "00:59:00"),
        ):
            with self.subTest(file=path.name), replaced(path, before, after):
                result = subprocess.run(
                    ["bash", script, "dry", panel.CAMPAIGN, "worker-1"],
                    capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
        with self.assertRaises(ValueError):
            panel.stage(self.root, panel.CAMPAIGN, self.report)

    def test_gate(self):
        data = self.report
        for k, v in (panel.HEADER | panel.first.SMOKES).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                panel.stage(
                    self.root,
                    panel.CAMPAIGN,
                    data | {k: int(v) if k == "trial_first" else 0},
                )
        for target, wrong in (
            (data["compiled"], dict(first_clip_calls=1)),
            (data["compiled"], dict(first_index_groups=4)),
            (data["batched"], dict(first_batch_checks=4)),
            (data["batched"], dict(job=panel.JOBS[0])),
            (data["compiled"]["coverage"], dict(fused=76799)),
            (data["comparison"], dict(matched_replay_ranks=7)),
        ):
            with patch.dict(target, wrong), self.assertRaises(ValueError):
                panel.stage(self.root, panel.CAMPAIGN, data)
        with self.assertRaises(ValueError):
            panel.stage(self.root, panel.first.CAMPAIGN, data)
        with patch.object(panel, "PANEL", "a" * 64), self.assertRaises(ValueError):
            panel.stage(self.root, panel.CAMPAIGN, data)
        self.assertFalse(any(self.root.iterdir()))


def campaign(stage):
    """Reuse the full seed replay with a local runtime and synthetic checkpoints."""
    replay = training.replay
    parent, inputs = replay.fixture.parent, training.inputs._inputs

    def registered_parent(folder):
        old = parent(folder)
        path = old.rename(old.with_name("parent-cueq-384-9662"))
        config = path / "runner.yaml"
        before = rerun.sha(config)
        config.write_text(config.read_text().replace(str(old), str(path)))
        record = path / "inputs.sha256"
        record.write_text(
            record.read_text()
            .replace(str(old), str(path))
            .replace(before, rerun.sha(config))
        )
        write(path / "summary.json", compare_runs.load_run(path)[0])
        return path

    def with_scheduler(folder, _):
        return inputs(folder, rehearsal.scheduler.scheduler)

    with (
        patch.object(rehearsal.scheduler, "panel", panel),
        patch.object(training, "JOBS", panel.JOBS),
        patch.object(replay, "PARENT", 9662),
        patch.object(replay.fixture, "parent", registered_parent),
        patch.object(training.inputs, "_inputs", with_scheduler),
    ):
        root = training.campaign(stage)
    stub = stage / "stub.py"
    stub.write_text(
        panel.replace_once(
            stub.read_text(),
            "(100 + job + seed) / 1000",
            "(800 + job % 100 + seed) / 1000",
        )
    )
    for key in (None, *training.PAIR.KEYS):
        # Keep the synthetic learning rates aligned with the real timing schema.
        if key is None:
            run = stage / rerun.PHASE_PROBE_REFERENCE
        else:
            folder = compare_runs.attempt(root, training.PAIR.side(key), key)
            run = compare_runs.run_path(folder)
        for path in (run / "metrics").glob("rank-*.jsonl"):
            path.write_text(path.read_text().replace('"lr": 0.01', '"lr": 0.0003'))
        write(run / "summary.json", compare_runs.load_run(run)[0])
        proof = run / "verified.json"
        write(proof, panel.audit._load(proof) | dict(lr=0.0003))
        if key is None:
            continue
        checkpoint = run / "checkpoints/epoch.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_text(run.name)
        checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
        write(proof, panel.audit._load(proof) | dict(sha256=rerun.sha(checkpoint)))
    raw = subprocess.check_output(
        [sys.executable, "-BS", "-m", training.PAIR.__name__, *map(str, panel.JOBS)],
        cwd=root,
        env={"PYTHONPATH": "baseline/src", "OF3_AUDIT_RANKS": "8"},
        timeout=45,
    )
    return root, json.loads(raw)


class Quality(rehearsal.PanelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.multiple(rehearsal, panel=panel, JOB=JOB))
        super().setUpClass()

    @classmethod
    def prepare(cls, stage, out):
        cls.root, cls.report = campaign(stage)
        out.mkdir()
        # The local replay owns the synthetic campaign name and input pins.
        with patch.multiple(
            panel, CAMPAIGN=cls.root.name, _pins=lambda: panel._bindings(cls.root)
        ):
            return panel.stage(out, cls.root.name, cls.report)

    def test_scores(self):
        result = self.local("read", JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertIs(panel.validate(data, self.report, int(JOB)), data)
        self.assertEqual(data["evaluations"], 10)
        self.assertEqual(data["checkpoints"], 2)
        self.assertEqual(data["seeds"], list(range(5)))
        self.assertEqual(
            panel.audit._load(self.out / "manifest.json")["analysis_job"],
            max(panel.JOBS),
        )
        (row,) = data["pairs"]
        self.assertEqual((row["compiled_job"], row["batched_job"]), panel.JOBS)
        for r in (row["selection"], row["rmsd"], *row["per_seed"]):
            self.assertEqual(r["delta"], r["batched"] - r["compiled"])
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"1 {side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        for private in (str(self.stage), self.root.name, "sha256"):
            self.assertNotIn(private, result.stdout.decode())
        for k, v in (panel.HEADER | panel.first.SMOKES).items():
            self.assertEqual(data[k], v)
            with self.subTest(field=k), self.assertRaises(ValueError):
                panel.validate(data | {k: 0}, self.report, int(JOB))
        with self.assertRaises(ValueError):
            panel.validate(data, self.report, int(JOB) + 1)
        with patch.dict(row, batched_job=panel.JOBS[0]), self.assertRaises(ValueError):
            panel.validate(data, self.report, int(JOB))
        with self.assertRaises(ValueError):
            panel.validate(data | {"seeds": [1, 2, 3, 4, 5]}, self.report, int(JOB))

    def test_scheduler(self):
        result = self.local("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        for job in (9634, 9635, 9662, *panel.first.SMOKES.values(), *panel.JOBS):
            self.assertNotEqual(self.local("check", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("check", PENDING="worker-2").returncode, 0)
        self.assertNotEqual(self.local("read", JOB, GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", "11111").returncode, 0)

    def test_receipts(self):
        trial = compare_runs.attempt(self.root, "candidate", "candidate-batched")
        run = compare_runs.run_path(trial)
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", "10041", "10042"),
            (self.root / "plan.json", '"parent_job": 9662', '"parent_job": 9702'),
            (trial / "audit.json", "audit-9635", "audit-8050"),
            (trial / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (
                run / "dispatch.json",
                '"_checked_index_batch": 12',
                '"_checked_index_batch": 4',
            ),
            (run / "checkpoints/epoch.ckpt", "10041", "10042"),
            (self.out / "timing.json", '"train_seed": 43', '"train_seed": 42'),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
            (self.out / "result.json", JOB, "1"),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.local("read", JOB)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
