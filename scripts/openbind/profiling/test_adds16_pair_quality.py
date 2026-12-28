"""Exercise the two-node addition panel on two synthetic candidate checkpoints."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_quality as panel
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_adds16_pair_check import fixture
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_quality import evaluate

ORIGINAL, FUSED = panel.JOBS
JOB = ORIGINAL + 100
RUNTIME = "runtime-8399.sha256"


def checkpoints(root, plan, pair):
    """Both jobs have candidate paths even though the evaluator uses two aliases."""
    stage = root.parents[1]
    smoke = stage / panel.SMOKE
    stock = stage / pair.delivery.SMOKE
    control = stage / pair.delivery.CONTROL
    for path in (
        stage / "env" / RUNTIME,
        stage / pair.stack16.PARENT / "verified.json",
        stage / rerun.GRAPH_REFERENCE / "verified.json",
        stock.parents[2] / "plan.json",
        control.parents[2] / "plan.json",
        control / "verified.json",
        smoke / "dispatch.json",
        smoke.parents[2] / "plan.json",
        root / "run_pair.sh",
        root / "submission/ids",
        *(
            root / side / "preflight" / name
            for side in ("candidate", "baseline")
            for name in ("core", "helpers")
        ),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    tree = root / "candidate"
    (tree / "plan").mkdir()
    ledger = []
    for mode, job in (("fused", FUSED), ("original", ORIGINAL)):
        key = "candidate-scale-" + mode
        attempt = tree / f"attempt-{job}"
        run = tree / "runs" / f"compare-turbo-768-{job}"
        ledger.append(f"candidate {key} {job}\n")
        (tree / "plan" / key).write_text(str(attempt))
        (attempt / "tools").mkdir(parents=True)
        (attempt / "tools" / pair.ENTRY).touch()
        (attempt / "verified").touch()
        (attempt / "id").write_text(str(job))
        (attempt / "run").write_text(str(run))
        (attempt / "job").write_text(f"exec python {pair.TOOLS}/{pair.ENTRY}\n")
        ckpt = run / "checkpoints/last.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_text(str(job))
        (run / "summary.json").touch()
        (run / RUNTIME).touch()
        write(run / "verified.json", dict(sha256=rerun.sha(ckpt)))
    (root / "submission/ids").write_text("".join(ledger))


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.out = cls.stage / "profiling/zip-eval-12345678"
        cls.out.mkdir(parents=True)
        cls.training = fixture(panel.JOBS)[0]
        cls.plan = panel.snapshot()
        with patch.object(panel, "snapshot", return_value=cls.plan):
            cls.dry = panel.stage(cls.out, panel.CAMPAIGN, cls.training)
        cls.shell = cls.out / panel.SCRIPT
        spec = spec_from_file_location("_adds_panel", cls.shell.with_suffix(".py"))
        cls.driver = module_from_spec(spec)
        spec.loader.exec_module(cls.driver)
        cls.root = cls.out.parent / panel.CAMPAIGN
        checkpoints(cls.root, cls.plan, cls.driver.pair)
        (cls.out / "config").write_text(f"{panel.CAMPAIGN} {ORIGINAL} {FUSED}\n")

    def setUp(self):
        self.enterContext(
            patch.object(self.driver.pair, "preflight", return_value=None)
        )
        self.extract = self.enterContext(
            patch.object(self.driver.pair, "extract", return_value=self.training)
        )
        self.enterContext(patch.object(self.driver.pair, "check_files"))

    def test_runner(self):
        self.assertRegex(
            self.dry,
            rf"^{ORIGINAL}/{FUSED}, 1 H100, 10 evaluations, runner [a-f0-9]{{64}}$",
        )
        self.assertEqual(
            panel.SMOKE,
            panel.pair.pair.SMOKE + "/candidate/runs/compare-turbo-768-9953",
        )
        self.assertEqual(self.driver.SMOKE, panel.SMOKE)
        self.assertEqual(
            self.driver.CORE,
            tuple(
                self.plan["manifests"][f"{side}/core"]
                for side in ("baseline", "candidate")
            ),
        )
        source = self.shell.read_text()
        for line in (
            *panel.pins(self.plan).values(),
            '"candidate candidate-scale-fused $fused"'
            r"$'\n'"
            '"candidate candidate-scale-original $original"',
            "for job in 9953 9367 9368 ",
            "if [[ $action != read ]]; then idle_worker; fi",
            "COMPLETED|0:0|8|1|39|96G|",
            "cmp -s runner.sha256",
            'verified["quality_job"]',
        ):
            self.assertIn(line, source)
        batch = self.shell.with_suffix(".sbatch").read_text()
        for line in (
            "#SBATCH --nodes=1",
            "#SBATCH --time=00:39:00",
            "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1",
            "(( original < SLURM_JOB_ID ))",
            'PYTHONPATH="$root/baseline/src"',
        ):
            self.assertIn(line, batch)
        for action in ("prepare", "score", "export"):
            self.assertIn(
                f"-m scripts.openbind.profiling.adds16_pair_quality {action}", batch
            )
        for args in (
            ("dry", panel.CAMPAIGN, "worker-11"),
            ("check", "repeat-00000000", "worker-3"),
            ("read", panel.CAMPAIGN, "../invalid", str(JOB)),
        ):
            result = subprocess.run(
                ["bash", self.shell, *args], env={}, capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
        with replaced(
            self.out / "timing.json",
            '"additions_smoke_job": 9953',
            '"additions_smoke_job": 9513',
        ):
            result = subprocess.run(
                ["bash", self.shell, "dry", panel.CAMPAIGN, "worker-3"],
                env={},
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_proof(self):
        # Execute the launcher's Python verification section against local paths.
        source = self.shell.read_text().split("<<'VERIFY'\n")[1].split("\nVERIFY\n")[0]
        proof = compile(source, "proof.py", "exec")
        with (
            chdir(self.root.parent),
            patch.object(sys, "path", list(sys.path)),
            patch.object(sys, "argv", ["-", panel.CAMPAIGN, str(ORIGINAL), str(FUSED)]),
            redirect_stdout(io.StringIO()) as output,
        ):
            exec(proof, {})
            self.extract.assert_called_once_with(self.root, ORIGINAL, FUSED)
            self.assertEqual(len(output.getvalue().splitlines()), 23)
            files = self.root / "candidate/runs"
            first, last = [
                files / f"compare-turbo-768-{j}/checkpoints/last.ckpt"
                for j in panel.JOBS
            ]
            backup = last.rename(last.with_suffix(".tmp"))
            try:
                last.hardlink_to(first)
                with self.assertRaises(SystemExit):
                    exec(proof, {})
            finally:
                backup.replace(last)

    def test_wrong_training(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        with self.assertRaises(ValueError):
            panel.stage(root, "repeat-00000000", self.training)
        for target, edits in (
            (self.training, dict(additions_smoke_job=9513)),
            (self.training, dict(reference_job=9367)),
            (self.training, dict(trial_first=False)),
            (self.training["original"], dict(job=FUSED)),
            (self.training["original"]["coverage"], dict(fused=1)),
            (self.training["fused"]["coverage"], dict(fused=153599)),
        ):
            with (
                self.subTest(edits=edits),
                patch.dict(target, edits),
                self.assertRaises(ValueError),
            ):
                panel.stage(root, panel.CAMPAIGN, self.training)
        self.assertFalse(any(root.iterdir()))
        with self.assertRaises(ValueError):
            panel.pins(self.plan | {"jobs": self.plan["jobs"][::-1]})

    def test_scores(self):
        driver = self.driver
        zq = driver.panel
        digest = zq.digest

        def signature(path):
            if Path(path).name == "train_pdb_subset.yaml":
                return zq.DATASET
            if Path(path).name == "baseline.py":
                return zq.CONFIG
            return digest(path)

        def score(root, arm, seed):
            run = zq.quality.endpoint(root, arm)
            job = ORIGINAL if arm == "native" else FUSED
            self.assertEqual(run, self.root / f"candidate/runs/compare-turbo-768-{job}")
            # The evaluator stub uses a small job suffix to construct bounded scores.
            alias = root / ("stub-2" if job == ORIGINAL else "stub-1")
            if not alias.exists():
                alias.symlink_to(run, target_is_directory=True)
            with patch.object(zq.quality, "endpoint", return_value=alias):
                evaluate(root, arm, seed)

        self.enterContext(patch.object(zq.quality, "evaluate", score))
        self.enterContext(
            patch.multiple(
                zq,
                ROUNDS=(1,),
                QUEUE=driver.QUEUE,
                digest=signature,
                manifest=driver.manifest,
                endpoint=driver.endpoint,
            )
        )
        self.enterContext(
            patch.dict(
                os.environ,
                STAGE=str(self.stage),
                SLURM_JOB_ID=str(JOB),
                RUNTIME="8399",
                PYTHONHASHSEED="42",
                OF3_TRIANGLE_BACKEND="native",
                WANDB_MODE="disabled",
            )
        )
        queue = zq.prepare(self.out, self.root, 8)
        self.assertEqual(
            queue,
            [
                (1, side, seed)
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        self.assertEqual(
            zq.graph.read(self.out / "manifest.json")["analysis_job"], ORIGINAL
        )
        for slot in queue:
            zq.score(self.out, *slot)
        data = driver.export(self.out)
        self.assertIs(panel.validate(data, self.training, JOB), data)
        (pair,) = data["pairs"]
        self.assertEqual((pair["original_job"], pair["fused_job"]), panel.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], -0.001)
        for target, edits in (
            (data, dict(quality_job=ORIGINAL)),
            (data, dict(additions_smoke_job=9513)),
            (data, dict(reference_job=9367)),
            (pair, dict(fused_job=ORIGINAL)),
            (pair["selection"], dict(delta=0.001)),
        ):
            with (
                self.subTest(edits=edits),
                patch.dict(target, edits),
                self.assertRaises(ValueError),
            ):
                panel.validate(data, self.training, JOB)
        with (
            replaced(self.out / "config", f"{ORIGINAL} {FUSED}", f"{FUSED} {ORIGINAL}"),
            self.assertRaises(ValueError),
        ):
            driver.export(self.out)
        with (
            replaced(
                self.root / "candidate/plan/candidate-scale-original",
                f"attempt-{ORIGINAL}",
                f"attempt-{FUSED}",
            ),
            self.assertRaises(ValueError),
        ):
            driver.export(self.out)
        scores = zq.folder(self.out, *queue[-1]) / "checked.json"
        with replaced(scores, str(JOB), str(JOB + 1)), self.assertRaises(ValueError):
            driver.export(self.out)
