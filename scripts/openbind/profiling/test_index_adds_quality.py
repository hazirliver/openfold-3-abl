"""Exercise the indexed additions panel with synthetic checkpoints and scores."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_quality as panel
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_index_batch_quality as rehearsal
from scripts.openbind.profiling import test_stack_adds_pair as adds
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_adds_pair import JOBS
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOB = str(JOBS[1] + 1)


def reference(*args):
    # Supply the real endpoint rate in the synthetic 9310 schedule.
    attempt, run, obs = campaign(*args)
    receipt = run / "verified.json"
    write(receipt, json.loads(receipt.read_bytes()) | dict(lr=0.0003))
    for path in (run / "metrics").glob("rank-*.jsonl"):
        path.write_text(path.read_text().replace('"lr": 0.01', '"lr": 0.0003'))
    return attempt, run, obs


def build(command, *, cwd):
    # Reuse the 810930-token indexed fixture and its private 9721 check. Use
    # indexed additions for both endpoints, keeping both checkpoints distinct.
    executable, flags, mode, code, *args = command
    for before, after in (
        (
            "f.adapt(root, f.prepare(root))",
            f"""from scripts.openbind.profiling import stack_adds_pair as pair
from scripts.openbind.profiling import stack_adds_pair_prepare as prep
from scripts.openbind.profiling import test_stack_adds_pair as adds
f.JOBS = {JOBS!r}
plan = adds.prepare(root, receiver_pair=True)
plan.update(nodes=1, per_node=8, train_seed=42)
prep.adapt(root, plan)""",
        ),
        ("f.pair.KEYS", "pair.KEYS"),
        ("side = f.pair.side(key)", 'side = "candidate"'),
        (
            "folder, run, _ = f.arm(root, ref, key, job, 5-i)",
            """folder, run = adds.arm(root, ref, key, job, 5-i)
    dispatch = run / "dispatch.json"
    calls = {rerun.INDEX_CALL: 8, "_checked_index_batch": 4}
    f.write(dispatch, pair.read(dispatch) | calls)""",
        ),
        (
            "print(json.dumps(f.pair.extract(root, *f.JOBS),allow_nan=False))",
            """subprocess.run([sys.executable,"-BS","-",*map(str,f.JOBS)],
    input=(root/"candidate/src/scripts/openbind/profiling/stack_adds_pair.py").read_bytes(),
    env={"PYTHONPATH":"candidate/src"}, cwd=root, check=True)""",
        ),
    ):
        code = replace_once(code, before, after)
    return subprocess.check_output([executable, flags, mode, code, *args], cwd=cwd)


class RegisteredPair(unittest.TestCase):
    def test_training_and_evaluation_ids(self):
        from scripts.openbind.profiling import test_index_adds_check as timing

        card = panel.check.card
        jobs = card.INDEX_ADDS.jobs
        report, _ = timing.fixture(jobs)
        scores = card.read(card.ROOT / "stack-adds-768-quality.json")
        evaluator = jobs[-1] + 17
        scores.update(
            quality_job=evaluator,
            smoke_job=9513,
            index_smoke_job=9721,
            combined_smoke_job=panel.pair.SMOKE_JOB,
        )
        scores["pairs"][0].update(original_job=jobs[0], fused_job=jobs[1])
        self.assertIs(panel.validate(scores, report, evaluator), scores)
        other, _ = timing.fixture(JOBS)
        with self.assertRaises(ValueError):
            panel.qualification(other)
        with self.assertRaises(ValueError):
            panel.validate(scores, report, evaluator + 1)
        with self.assertRaises(ValueError):
            panel.validate(scores | dict(index_smoke_job=9513), report, evaluator)
        with (
            patch.dict(scores["pairs"][0], fused_job=jobs[0]),
            self.assertRaises(ValueError),
        ):
            panel.validate(scores, report, evaluator)


class Quality(rehearsal.PanelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.multiple(rehearsal, panel=panel, JOB=JOB))
        super().setUpClass()

    @classmethod
    def prepare(cls, stage, out):
        with patch.object(rehearsal.scheduler, "panel", panel):
            rehearsal.scheduler.scheduler(stage)
        adds.smoke(stage)
        with patch.multiple(
            rehearsal,
            timing=panel.pair,
            reference=reference,
            subprocess=SimpleNamespace(check_output=build),
        ):
            cls.root, cls.report = rehearsal.campaign(stage)
        out.mkdir()
        return panel.stage(out, rehearsal.NAME, cls.report)

    def test_readback(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read", JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        (row,) = data.pop("pairs")
        self.assertEqual(
            data,
            dict(
                crop=768,
                depth=8,
                world_size=8,
                train_seed=42,
                background_delivery=True,
                checkpoint_step=400,
                checkpoints=2,
                evaluations=10,
                targets=4,
                rollouts=5,
                seeds=list(range(5)),
                quality_job=int(JOB),
                reference_job=9310,
                smoke_job=9513,
                index_smoke_job=9721,
                combined_smoke_job=panel.pair.SMOKE_JOB,
            ),
        )
        self.assertEqual((row["original_job"], row["fused_job"]), JOBS)
        self.assertEqual([r["seed"] for r in row["per_seed"]], list(range(5)))
        for r in (row["selection"], row["rmsd"], *row["per_seed"]):
            self.assertEqual(r["delta"], r["fused"] - r["original"])
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"1 {side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        for private in (str(self.stage), rehearsal.NAME, "sha256"):
            self.assertNotIn(private, result.stdout.decode())

    def test_runner(self):
        script = (self.snapshot / panel.SCRIPT).read_text()
        batch = (self.snapshot / panel.SCRIPT.with_suffix(".sbatch")).read_text()
        self.assertIn("#SBATCH --time=00:39:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
        self.assertIn('PYTHONPATH="$root/baseline/src"', batch)
        self.assertEqual(rerun.sha(self.root / "plan.json"), panel.pair.PLAN)
        for pin in (
            self.digest,
            panel.pair.PLAN,
            panel.pair.HELPERS,
            panel.pair.REPORT,
            panel.pair.WORKER,
            panel.pair.index.live.CORE,
        ):
            self.assertIn(pin, script)
        self.assertNotEqual(self.local("check", PENDING="worker-2").returncode, 0)
        self.assertNotEqual(self.local("check", FAILED=str(JOBS[0])).returncode, 0)
        self.assertNotEqual(self.local("read", JOB, GPUS="2").returncode, 0)
        with replaced(self.out / "result.json", JOB, "1"):
            self.assertNotEqual(self.local("read", JOB).returncode, 0)

    def test_receipts(self):
        empty = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for target, wrong in (
            (self.report, dict(combined_smoke_job=0)),
            (self.report, dict(index_smoke_job=9513)),
            (self.report["original"], dict(first_index_calls=0)),
            (self.report["fused"], dict(first_batch_checks=0)),
            (self.report["fused"], dict(job=0)),
            (self.report["fused"], dict(job=JOBS[0])),
        ):
            with patch.dict(target, wrong), self.assertRaises(ValueError):
                panel.stage(empty, rehearsal.NAME, self.report)
        for name in ("repeat-XXXXXXXX", "repeat-00000000", panel.original.CAMPAIGN):
            with self.assertRaises(ValueError):
                panel.stage(empty, name, self.report)
        self.assertFalse(any(empty.iterdir()))

    def test_distinct_endpoints(self):
        control, trial = [
            self.root / f"candidate/runs/compare-turbo-768-{job}/checkpoints/epoch.ckpt"
            for job in JOBS
        ]
        saved = trial.rename(trial.with_suffix(".saved"))
        try:
            trial.hardlink_to(control)
            self.assertNotEqual(self.local("check").returncode, 0)
        finally:
            saved.replace(trial)


if __name__ == "__main__":
    unittest.main()
