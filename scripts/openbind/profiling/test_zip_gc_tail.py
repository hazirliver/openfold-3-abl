"""Synthetic score receipts for both clean collection job orders."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import panel_tail, zip_gc_quality, zip_gc_tail
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_quality import evaluate

panel = zip_gc_quality.panel
HERE = Path(__file__).resolve().parent


def fixture(out, job):
    for name in ("zip_quality.py", "zip_results.py"):
        shutil.copyfile(HERE / name, out / name)
    (out / "id").write_text(str(job))
    (out / "verified").touch()
    name, a, b = zip_gc_tail.PANELS[job]
    spec = {}
    for side, training in zip(panel.ARMS, (a, b), strict=True):
        run = out / f"private-{training}"
        checkpoint = run / "checkpoints/last.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_text(run.name)
        spec[side] = dict(job=training, checkpoint=panel.digest(checkpoint))
    record = dict(
        first=name,
        campaign=name,
        pairs=[spec],
        gc_clean=True,
        analysis_job=max(a, b),
        runner=panel.digest(panel.__file__),
    )
    write(out / "manifest.json", record)
    for side, arm in panel.ARMS.items():
        for seed in range(5):
            folder = panel.folder(out, 1, side, seed)
            folder.mkdir(parents=True)
            run = out / f"private-{spec[side]['job']}"
            with patch.object(panel.quality, "endpoint", return_value=run):
                evaluate(out / "round-1", arm, seed)
            score = panel.graph.read(folder / "scores.json")
            for row in score["targets"].values():
                for key in row:
                    row[key] = 0.8 + seed / 100
            if side == "candidate":
                targets = list(score["targets"].values())
                # The greatest RMSD increase and selection shift can differ.
                delta = 0.08 if seed == 3 else -0.01
                if job == 9511:
                    delta = -delta
                targets[0]["lddt_intra_rna"] += delta
                targets[0]["rmsd"] -= 0.04
                targets[1]["rmsd"] += 0.12
            write(folder / "scores.json", score)
            checked = panel.check(out, record, 1, side, seed)
            write(folder / "checked.json", dict(checked, quality_job=job))
    pair = zip_gc_quality.summarize(out, 1, spec)
    write(
        out / "result.json",
        dict(
            crop=384,
            depth=12,
            world_size=8,
            cpu_job=9330,
            quality_job=job,
            train_seed=42,
            checkpoint_step=400,
            checkpoints=2,
            evaluations=10,
            targets=4,
            rollouts=5,
            seeds=list(range(5)),
            pairs=[pair],
            background_delivery=True,
            gc_schedule=True,
            gc_clean=True,
        ),
    )
    return pair


class TailTests(unittest.TestCase):
    def execute(self, out):
        return subprocess.run(
            [sys.executable, "-BS", "-"],
            cwd=out,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONPATH=str(HERE.parents[2])),
            input=Path(zip_gc_tail.__file__).read_text(),
        )

    def test_orders(self):
        def numeric(value):
            if isinstance(value, list):
                return all(map(numeric, value))
            if isinstance(value, dict):
                return all(map(numeric, value.values()))
            return type(value) in (int, float)

        for job in (9511, 9547):
            with self.subTest(job=job), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp).resolve()
                original = fixture(out, job)
                before = {p: p.stat().st_mtime_ns for p in out.rglob("*")}
                proc = self.execute(out)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(
                    before, {p: p.stat().st_mtime_ns for p in out.rglob("*")}
                )
                info = json.loads(proc.stdout)
                self.assertTrue(numeric(info))
                for name in [str(out), "private", "repeat-", *panel.quality.PANEL]:
                    self.assertNotIn(name, proc.stdout)
                self.assertEqual(info["control_job"], original["control_job"])
                self.assertEqual(info["scheduled_job"], original["scheduled_job"])
                self.assertEqual(
                    info["selection_positive_seeds"], 4 if job == 9511 else 1
                )
                self.assertAlmostEqual(
                    info["selection"]["delta"], original["selection"]["delta"]
                )
                self.assertAlmostEqual(info["rmsd"]["delta"], 0.02)
                special = info["per_seed"][3]
                self.assertAlmostEqual(
                    special["dominant_selection"], original["per_seed"][3]["delta"]
                )
                self.assertAlmostEqual(special["other_targets"], 0)
                self.assertAlmostEqual(special["same_target_rmsd_delta"], -0.04)
                self.assertAlmostEqual(special["max_rmsd_delta"], 0.12)
                self.assertEqual(special["same_target"], 0)
                self.assertAlmostEqual(
                    special["selection_delta_without_seed"],
                    fmean(r["delta"] for r in original["per_seed"] if r["seed"] != 3),
                )

    def test_bad_evidence(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        fixture(out, 9547)
        slot = panel.folder(out, 1, "candidate", 3)
        for path, old, new in (
            (out / "result.json", '"control_job": 9522', '"control_job": 9523'),
            (out / "result.json", '"seed": 3', '"seed": 4'),
            (out / "result.json", '"gc_clean": true', '"gc_clean": 1'),
            (out / "result.json", '"delta":', '"delta": 0, "extra":'),
            (slot / "checked.json", '"quality_job": 9547', '"quality_job": 9511'),
            (slot / "scores.json", '"seed": 3', '"seed": 2'),
            (out / "manifest.json", '"job": 9523', '"job": 9522'),
            (out / "id", "9547", "9479"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                proc = self.execute(out)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stdout, "")
                self.assertNotIn(str(out), proc.stderr)
                self.assertNotIn("private", proc.stderr)

    def test_heterogeneous_eligibility(self):
        left = {t: dict(a=0.25, rmsd=1.0) for t in range(4)}
        left[2]["b"] = 0.6
        right = {k: dict(v) for k, v in left.items()}
        right[2].update(b=0.4, rmsd=2.0)
        right[0]["a"] += 0.4
        q = dict(
            selection=dict(native=0.46, candidate=0.38),
            weights=dict(a=2.0, b=3.0),
            metrics=dict(a=dict(targets=list(left)), b=dict(targets=[2])),
        )
        parts = panel_tail.contribution(q, left, right, -0.08)
        result = zip_gc_tail.explain(q, left, right)
        self.assertAlmostEqual(result["dominant_selection"], parts[2])
        self.assertAlmostEqual(result["other_targets"], parts[0])
        self.assertEqual(result["same_target"], 1)
        right[1]["b"] = 1.0
        with self.assertRaises(ValueError):
            zip_gc_tail.explain(q, left, right)


if __name__ == "__main__":
    unittest.main()
