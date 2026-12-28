"""Rehearse the indexed optimizer panel on local receipts and a stub scheduler."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import index_optimizer_quality as panel
from scripts.openbind.profiling import test_index_batch_quality as rehearsal
from scripts.openbind.profiling import test_stack_optimizer_pair as training
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_adds_pair import _private
from scripts.openbind.profiling.test_index_adds_quality import reference
from scripts.openbind.profiling.test_index_optimizer_check import fixture
from scripts.openbind.profiling.test_stack_adds_pair_rank import example

JOB = "12520"


def _reference(stage):
    """Give the synthetic 9310 schedule its actual timed token count."""
    attempt, run, obs = reference(
        (stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5
    )
    shutil.copyfile(stage / "env/runtime-8399.sha256", run / "runtime-8399.sha256")
    n, remainder = divmod(810930, 180 * 8)
    counts = [
        [n + (0 <= 8 * (i - 20) + r < remainder) for r in range(8)] for i in range(200)
    ]
    for rank in range(8):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row, batch in zip(rows[1:-2], counts, strict=True):
            row["microbatches"][0]["valid_tokens"] = batch[rank]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(run / "summary.json", compare_runs.load_run(run)[0])
    audit = attempt / "audit.json"
    data = json.loads(audit.read_bytes())
    data["epochs"][1]["input_hashes"]["valid_tokens"] = hashlib.sha256(
        json.dumps(counts).encode()
    ).hexdigest()
    write(audit, data)
    return attempt, run, obs


def campaign(stage):
    ref = _reference(stage)
    root = stage / "profiling" / panel.CAMPAIGN
    root.mkdir()
    folder = panel.pair.stage(stage / "checkout")
    _private(
        folder,
        """
from scripts.openbind.profiling import stack_optimizer_pair_prepare as prep
root = Path(sys.argv[1])
plan = rerun.prepare(root, "suite", rerun.BASE, 1, crop=768, candidate="turbo",
                     candidate_name="stack-compile", experiment="stack-compile",
                     shared_prefetch=8, turbo_runtime=8399,
                     receiver_pair=True, receiver_loop=True)
plan.update(nodes=1, per_node=8, train_seed=42)
prep.adapt(root, plan)
""",
        root,
    )
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for i, key in enumerate(training.pair.KEYS):
        side = training.pair.side(key)
        dry = compare_runs.attempt(root, side, key)
        with patch.object(training, "JOBS", panel.JOBS):
            attempt, run = training.fixture(root, ref, i)
        shutil.copyfile(dry / "job", attempt / "job")
        shutil.copytree(dry / "tools", attempt / "tools", dirs_exist_ok=True)
        path = run / "dispatch.json"
        extra = {rerun.INDEX_CALL: 8, panel.pair.rank.BATCH_CALL: 4}
        write(path, training.pair.read(path) | extra)
        for rank in range(8):
            write(attempt / f"rank-{rank}/adds-counts.json", example(rank, "fused"))
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        receipt = run / "verified.json"
        write(receipt, training.pair.read(receipt) | dict(sha256=rerun.sha(ckpt)))
        ledger.append(f"{side} {key} {panel.JOBS[i]}\n")
    (root / "submission/ids").write_text("".join(ledger))
    raw = subprocess.check_output(
        [sys.executable, "-BS", "-", *map(str, panel.JOBS)],
        cwd=root,
        env={"PYTHONPATH": "baseline/src"},
        input=(folder / panel.pair.READER).read_bytes(),
    )
    return root, json.loads(raw)


class RegisteredPair(unittest.TestCase):
    def test_gate(self):
        report, _ = fixture()
        self.assertIs(panel.qualification(report), panel.card.INDEX_OPTIMIZER)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for target, wrong in (
            (report, dict(optimizer_smoke_job=9968)),
            (report["compiled"], dict(first_clip_calls=1)),
            (report["batched"], dict(first_batch_checks=0)),
            (report["batched"], dict(job=panel.JOBS[0])),
            (report["compiled"]["coverage"], dict(fused=76799)),
            (report["comparison"], dict(matched_replay_ranks=7)),
        ):
            with patch.dict(target, wrong), self.assertRaises(ValueError):
                panel.stage(root, panel.CAMPAIGN, report)
        for name in (panel.template.original.CAMPAIGN, "repeat-XXXXXXXX"):
            with self.assertRaises(ValueError):
                panel.stage(root, name, report)
        self.assertFalse(any(root.iterdir()))


class Quality(rehearsal.PanelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(
            patch.multiple(rehearsal, panel=panel, NAME=panel.CAMPAIGN, JOB=JOB)
        )
        super().setUpClass()

    @classmethod
    def prepare(cls, stage, out):
        with patch.object(rehearsal.scheduler, "panel", panel):
            rehearsal.scheduler.scheduler(stage)
        # The older synthetic evaluator uses three-digit jobs in its scores.
        # Keep the panel scores in [0, 1] for the five-digit job identifiers.
        stub = stage / "stub.py"
        stub.write_text(
            panel.replace_once(
                stub.read_text(),
                "(100 + job + seed) / 1000",
                "(800 + job % 100 + seed) / 1000",
            )
        )
        cls.root, cls.report = campaign(stage)
        out.mkdir()
        return panel.stage(out, panel.CAMPAIGN, cls.report)

    def test_scores(self):
        result = self.local("read", JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertIs(panel.validate(data, self.report, int(JOB)), data)
        self.assertEqual(data["evaluations"], 10)
        self.assertEqual(data["checkpoints"], 2)
        self.assertEqual(data["seeds"], list(range(5)))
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
        for private in (str(self.stage), panel.CAMPAIGN, "sha256"):
            self.assertNotIn(private, result.stdout.decode())
        with self.assertRaises(ValueError):
            panel.validate(data, self.report, int(JOB) + 1)
        for key in panel.SMOKES:
            with patch.dict(data, {key: 0}), self.assertRaises(ValueError):
                panel.validate(data, self.report, int(JOB))
        with patch.dict(row, batched_job=panel.JOBS[0]), self.assertRaises(ValueError):
            panel.validate(data, self.report, int(JOB))

    def test_pins(self):
        self.assertEqual(self.local("check").returncode, 0)
        script = self.snapshot / panel.SCRIPT
        batch = script.with_suffix(".sbatch").read_text()
        for arg in (
            "--time=00:39:00",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--cpus-per-task=8",
            "--mem=96G",
            'PYTHONPATH="$root/baseline/src"',
        ):
            self.assertIn(arg, batch)
        for pin in (
            self.digest,
            panel.pair.PLAN,
            panel.pair.HELPERS,
            panel.pair.REPORT,
            panel.pair.WORKER,
            panel.pair.index.live.VERIFIER,
            panel.pair.index.live.CORE,
            panel.pair.smoke.CORE,
            panel.pair.FILES["adds_fast.py"],
        ):
            self.assertIn(pin, script.read_text())
        with replaced(self.snapshot / "timing.json", '"fused": 76800', '"fused": 0'):
            result = subprocess.run(
                ["bash", script, "dry", panel.CAMPAIGN, "worker-1"],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_scheduler(self):
        for job in (*panel.SMOKES.values(), *panel.JOBS):
            self.assertNotEqual(self.local("check", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("check", PENDING="worker-2").returncode, 0)
        self.assertNotEqual(self.local("read", JOB, GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", "11111").returncode, 0)

    def test_receipts(self):
        attempt = compare_runs.attempt(self.root, "candidate", "candidate-batched")
        run = compare_runs.run_path(attempt)
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "plan.json", panel.pair.HELPERS, "a" * 64),
            (
                attempt / "tools" / panel.pair.original.ENTRY,
                "import ",
                "#change\nimport ",
            ),
            (attempt / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (
                run / "dispatch.json",
                '"_checked_index_batch": 4',
                '"_checked_index_batch": 3',
            ),
            (run / "checkpoints/epoch.ckpt", "10013", "10012"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
            (self.out / "result.json", JOB, "1"),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.local("read", JOB)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
