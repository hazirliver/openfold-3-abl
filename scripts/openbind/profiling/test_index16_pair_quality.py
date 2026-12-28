"""Exercise the 16-rank indexing panel on a local scheduler with stub scores."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_launch as launch
from scripts.openbind.profiling import index16_pair_quality as panel
from scripts.openbind.profiling import test_index16_pair as timing
from scripts.openbind.profiling import test_index_batch_quality as rehearsal
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh

NAME = "repeat-ABCDEFGH"
JOB = "9903"


def campaign(stage):
    # Keep the scheduler's stub runtime when building both archived references.
    tar = stage / "env/runtime-8399.tar"
    runtime = tar.with_suffix(".sha256")
    archive, signature = tar.read_bytes(), runtime.read_bytes()
    schedule = timing.base.stage_fixture(stage)
    tar.write_bytes(archive)
    runtime.write_bytes(signature)
    (stage / "pilot.verified").write_text(
        f"{rerun.sha(stage / 'pilot.sha256')}  pilot.sha256\n"
    )
    for run in (schedule, stage / pair.stack16.PARENT):
        (run / runtime.name).write_bytes(signature)
        write(run / "summary.json", compare_runs.load_run(run)[0])
    _, _, smoke = timing.base.campaign_fixture(stage, timing.base.ArchiveJob(9367))
    _, _, control = timing.base.campaign_fixture(
        stage, timing.base.ArchiveJob(9368), smoke
    )
    timing.prefix(stage)
    root = stage / "profiling" / NAME
    root.mkdir()
    plan = timing.prepare.adapt(root, fresh(root))
    # Match the private launcher's rerun.py and helper manifests in both trees.
    private = launch.stage(stage / "private")
    for side in pair.SIDES:
        shutil.copyfile(
            private / "rerun.py", root / side / "src" / panel.TOOLS / "rerun.py"
        )
        timing.prepare.base._manifests(root / side, plan, "helpers")
    launch.verify(plan)
    expected = panel.snapshot()
    if plan != expected:
        raise AssertionError([key for key in plan if plan[key] != expected.get(key)])
    (root / "plan.json").write_text(json.dumps(expected, indent=2) + "\n")
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for key, job in zip(pair.KEYS, timing.JOBS, strict=True):
        _, run = timing.arm(root, control, key, job)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        path = run / "verified.json"
        write(path, pair.read(path) | dict(sha256=rerun.sha(ckpt)))
        ledger.append(f"{pair.side(key)} {key} {job}\n")
    (root / "submission/ids").write_text("".join(ledger))
    # The private queue reader has 16-rank guards. Use it as on the cluster.
    result = subprocess.check_output(
        [sys.executable, "-BS", "-", *map(str, timing.JOBS)],
        cwd=root,
        input=(root / "candidate/src" / panel.TOOLS / "index16_pair.py").read_bytes(),
        env=dict(PYTHONPATH="candidate/src"),
    )
    return root, json.loads(result)


class Panel(rehearsal.PanelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(
            patch.multiple(rehearsal, panel=panel, NAME=NAME, JOB=JOB)
        )
        super().setUpClass()

    @classmethod
    def local(cls, action, job=JOB, **env):
        return super().local(action, job=job, **env)

    @classmethod
    def prepare(cls, stage, out):
        with patch.object(rehearsal.scheduler, "panel", panel):
            rehearsal.scheduler.scheduler(stage)
        cls.root, cls.report = campaign(stage)
        out.mkdir()
        return panel.stage(out, NAME, cls.report)

    def test_export(self):
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["reference_job"], 9368)
        self.assertEqual(data["index_smoke_job"], 9887)
        self.assertEqual(data["quality_job"], int(JOB))
        self.assertEqual(data["train_seed"], 42)
        self.assertEqual(data["checkpoint_step"], 400)
        self.assertEqual(data["world_size"], 16)
        self.assertEqual(data["evaluations"], 10)
        self.assertEqual(data["seeds"], list(range(5)))
        (scores,) = data["pairs"]
        self.assertEqual((scores["control_job"], scores["indexed_job"]), timing.JOBS)
        for row in (scores["selection"], scores["rmsd"], *scores["per_seed"]):
            self.assertEqual(row["delta"], row["indexed"] - row["control"])
            self.assertAlmostEqual(row["delta"], 0.001)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {side} {seed}" for seed in range(5) for side in pair.SIDES],
        )
        for private in ("native", "bounded", "decoder", "sha256", str(self.stage)):
            self.assertNotIn(private, result.stdout.decode())
        manifest = pair.read(self.out / "manifest.json")
        self.assertEqual(manifest["training"], self.report)
        self.assertEqual(manifest["analysis_job"], timing.JOBS[1])
        self.assertEqual(manifest["plan"], rerun.sha(self.root / "plan.json"))

    def test_source_and_placement(self):
        shell = self.snapshot / panel.SCRIPT
        batch = shell.with_suffix(".sbatch").read_text()
        self.assertIn("#SBATCH --time=00:39:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
        self.assertIn("#SBATCH --nodes=1", batch)
        self.assertIn('PYTHONPATH="$root/baseline/src"', batch)
        for digest in panel.pins(pair.read(self.root / "plan.json")).values():
            self.assertIn(digest, shell.read_text())
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for env in (
            dict(PENDING="worker-2"),
            *(dict(FAILED=str(j)) for j in (9887, *timing.JOBS)),
        ):
            with self.subTest(env=env):
                self.assertNotEqual(self.local("submit", **env).returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9902").returncode, 0)
        for args in (
            ("dry", NAME, "worker-11"),
            ("check", "repeat-12345678", "worker-0"),
            ("read", NAME, "../test", JOB),
        ):
            result = subprocess.run(["bash", shell, *args], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")

    def test_timing_roles(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for section, change in (
            (self.report, dict(index_smoke_job=9367)),
            (self.report, dict(world_size=8)),
            (self.report["control"], dict(job=9902)),
            (self.report["indexed"], dict(job=9902.0)),
            (self.report["indexed"], dict(first_index_calls=19)),
            (self.report["control"], dict(first_index_calls=1)),
            (self.report["indexed"], dict(checkpoint_step=399)),
            (self.report["comparison"], dict(matched_replay_ranks=15)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(section, change),
                self.assertRaises(ValueError),
            ):
                panel.stage(root, NAME, self.report)
        self.assertFalse(any(root.iterdir()))

    def test_checkpoint_and_ledger(self):
        ledger = self.root / "submission/ids"
        with replaced(ledger, "9902", "9901"):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.local("read").returncode, 0)
        for side, key, job in zip(pair.SIDES, pair.KEYS, timing.JOBS, strict=True):
            path = compare_runs.run_path(compare_runs.attempt(self.root, side, key))
            with (
                self.subTest(side=side),
                replaced(path / "checkpoints/epoch.ckpt", str(job), "9999"),
            ):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")

    def test_reject_tampering(self):
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (
                self.out / "timing.json",
                '"index_smoke_job": 9887',
                '"index_smoke_job": 9367',
            ),
            (self.out / "result.json", JOB, "9999"),
            (self.root / "plan.json", launch.HELPERS, "0" * 64),
            (self.stage / panel.SMOKE / "dispatch.json", rerun.INDEX_CALL, "changed"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
