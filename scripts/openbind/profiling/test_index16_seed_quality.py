"""Offline dry run and ten synthetic seed-43 EMA scores in logical arm order."""

import json
import os
import subprocess
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_seed_quality as panel
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_index16_seed_check import fixture
from scripts.openbind.profiling.test_zip_quality import evaluate

JOB = 9900


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.out = cls.stage / "profiling/zip-eval-12345678"
        cls.out.mkdir(parents=True)
        cls.training, _ = fixture(panel.JOBS)
        cls.plan = panel.snapshot()
        with patch.object(panel, "snapshot", return_value=cls.plan):
            cls.dry = panel.stage(cls.out, panel.CAMPAIGN, cls.training)
        cls.shell = cls.out / panel.SCRIPT
        spec = spec_from_file_location("_panel", cls.shell.with_suffix(".py"))
        cls.driver = module_from_spec(spec)
        spec.loader.exec_module(cls.driver)

    def test_runner(self):
        self.assertRegex(
            self.dry, r"^9893/9892, 1 H100, 10 evaluations, runner [a-f0-9]{64}$"
        )
        source = self.shell.read_text()
        verify = source.split("<<'VERIFY'\n")[1].split("\nVERIFY\n")[0]
        compile(verify, "proof.py", "exec")
        for pin in (
            *panel.pins(self.plan).values(),
            panel.DELIVERY,
            panel.pair.base.QUEUE,
        ):
            self.assertIn(pin, source)
        for line in (
            '"candidate candidate-scale-indexed $indexed"'
            r"$'\n'"
            '"baseline candidate-scale-control $control"',
            "for job in 9695 9891 ",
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
            "(( control < SLURM_JOB_ID ))",
            'PYTHONPATH="$root/baseline/src"',
        ):
            self.assertIn(line, batch)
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
            self.out / "timing.json", '"smoke_job": 9695', '"smoke_job": 9367'
        ):
            result = subprocess.run(
                ["bash", self.shell, "dry", panel.CAMPAIGN, "worker-3"],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_wrong_training(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        with self.assertRaises(ValueError):
            panel.stage(root, "repeat-00000000", self.training)
        for target, edits in (
            (self.training, dict(index_smoke_job=9887)),
            (self.training, dict(train_seed=42)),
            (self.training, dict(same_pair_placement=False)),
            (self.training["control"], dict(job=9892)),
            (self.training["control"], dict(first_index_splits=0)),
            (self.training["indexed"], dict(first_batch_checks=0)),
            (self.training["indexed"], dict(first_index_calls=20)),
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
        root = self.out.parent / panel.CAMPAIGN
        runtime = "runtime-8399.sha256"
        (self.out / "config").write_text(panel.CAMPAIGN + " 9893 9892\n")
        plain = self.stage / self.plan["stack16_smoke_reference"]
        smoke = self.stage / panel.pair.SMOKE
        graph = self.stage / driver.pair.rerun.GRAPH_REFERENCE
        for path in (
            self.stage / "env" / runtime,
            self.stage / driver.pair.stack16.PARENT / "verified.json",
            plain / "dispatch.json",
            plain.parents[2] / "plan.json",
            smoke / "dispatch.json",
            smoke.parents[2] / "plan.json",
            graph / "summary.json",
            graph / "verified.json",
            root / "submission/ids",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (root / "plan.json").write_text(json.dumps(self.plan, indent=2) + "\n")
        self.enterContext(
            patch.object(driver.pair, "preflight", return_value=self.plan)
        )
        self.enterContext(
            patch.object(driver.pair, "extract", return_value=self.training)
        )
        self.enterContext(
            patch.multiple(
                driver.pair.delivery,
                SMOKE=self.plan["stack16_smoke_reference"],
                CPU=dict(receipt_sha256=self.plan["stack16_audit_sha256"]),
                create=True,
            )
        )

        def endpoint(root, index, side, job):
            # The stub evaluator uses the directory suffix to compute its score.
            folder = root / side / f"stub-{job - 9800}"
            path = folder / "checkpoints/last.ckpt"
            if not path.exists():
                path.parent.mkdir(parents=True)
                path.write_text(str(job))
                (folder / runtime).touch()
            return folder, dict(checkpoint=rerun.sha(path), job=job)

        digest = zq.digest

        def signature(path):
            if Path(path).name == "train_pdb_subset.yaml":
                return zq.DATASET
            if Path(path).name == "baseline.py":
                return zq.CONFIG
            return digest(path)

        self.enterContext(patch.object(driver, "endpoint", endpoint))
        self.enterContext(patch.object(zq.quality, "evaluate", evaluate))
        self.enterContext(
            patch.multiple(
                zq,
                ROUNDS=(1,),
                QUEUE=driver.QUEUE,
                digest=signature,
                manifest=driver.manifest,
                endpoint=endpoint,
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
        queue = zq.prepare(self.out, root, 8)
        self.assertEqual(len(queue), 10)
        self.assertEqual(
            zq.graph.read(self.out / "manifest.json")["analysis_job"], 9893
        )
        for slot in queue:
            zq.score(self.out, *slot)
        data = driver.export(self.out)
        self.assertIs(panel.validate(data, self.training, JOB), data)
        (pair,) = data["pairs"]
        self.assertEqual((pair["control_job"], pair["indexed_job"]), panel.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], -0.001)
        for target, edits in (
            (data, dict(quality_job=9893)),
            (data, dict(index_smoke_job=9887)),
            (data, dict(reference_job=9368)),
            (pair, dict(indexed_job=9893)),
            (pair["selection"], dict(delta=0.001)),
        ):
            with (
                self.subTest(edits=edits),
                patch.dict(target, edits),
                self.assertRaises(ValueError),
            ):
                panel.validate(data, self.training, JOB)
        with (
            replaced(self.out / "config", "9893 9892", "9892 9893"),
            self.assertRaises(ValueError),
        ):
            driver.export(self.out)
        scores = zq.folder(self.out, *queue[-1]) / "checked.json"
        with replaced(scores, str(JOB), "9999"), self.assertRaises(ValueError):
            driver.export(self.out)
