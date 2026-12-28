"""Exercise isolated ZIP evaluation with synthetic checkpoints and scores."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_quality as zq
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_results import campaign


def evaluate(root, arm, seed):
    """Stub only the GPU evaluator. Match the original panel and weight schema."""
    run = zq.quality.endpoint(root, arm)
    job = int(run.name.split("-")[-1])
    v = (100 + job + seed) / 1000
    weights = dict(
        lddt_inter_ligand_dna=5.0,
        lddt_inter_ligand_rna=2.0,
        lddt_inter_protein_dna=10.0,
        lddt_inter_protein_ligand=10.0,
        lddt_inter_protein_protein=20.0,
        lddt_inter_protein_rna=2.0,
        lddt_intra_dna=4.0,
        lddt_intra_ligand=20.0,
        lddt_intra_protein=20.0,
        lddt_intra_rna=16.0,
        rasa=10.0,
    )
    keys = {
        "7kud": ["lddt_intra_complex", "lddt_intra_rna"],
        "7ohe": ["lddt_intra_complex", "lddt_intra_dna"],
        "7fb8": [
            "dockq_protein_protein_w",
            "lddt_inter_protein_protein",
            "lddt_intra_complex",
            "lddt_intra_protein",
        ],
        "7vus": ["lddt_inter_protein_ligand", "rasa"],
    }
    write(
        root / "quality" / arm / str(seed) / "scores.json",
        dict(
            arm=arm,
            seed=seed,
            checkpoint=zq.digest(run / "checkpoints/last.ckpt"),
            dataset=zq.DATASET,
            torch="2.10.0+cu128",
            weights=weights,
            targets={
                t: dict.fromkeys(fields + ["gdt_ts", "rmsd"], v)
                for t, fields in keys.items()
            },
        ),
    )


def command(root, out, *args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "zip_quality.py", *args],
        cwd=out,
        env=dict(os.environ, PYTHONPATH=str(root / "candidate/src")),
        capture_output=True,
        text=True,
    )


def output(path):
    path.mkdir()
    for helper in (zq, zq.zip_results):
        shutil.copy(helper.__file__, path)
    return path


class ZipQualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        (base / "env").mkdir()
        (base / "env/runtime-8399.sha256").write_text("d" * 64)
        (base / "pilot").mkdir()
        dataset = base / "pilot/train_pdb_subset.yaml"
        dataset.write_text("fixture")
        original = zq.digest
        cls.enterClassContext(
            patch.object(
                zq, "digest", lambda p: zq.DATASET if p == dataset else original(p)
            )
        )
        cls.enterClassContext(
            patch.dict(
                os.environ,
                STAGE=str(base),
                RUNTIME="8399",
                SLURM_JOB_ID="100",
                OF3_TRIANGLE_BACKEND="native",
                WANDB_MODE="disabled",
                PYTHONHASHSEED="42",
            )
        )
        cls.runs = {}
        for depth in (8, 12):
            root = campaign(base / f"repeat-{depth:08d}", depth)
            for side in zq.ARMS:
                for run in (root / side / "runs").iterdir():
                    path = run / "checkpoints/last.ckpt"
                    path.parent.mkdir()
                    path.write_text(run.name)
                    ref = run / "verified.json"
                    write(ref, dict(zq.graph.read(ref), sha256=zq.digest(path)))
            out = output(base / f"zip-eval-{depth:08d}")
            result = command(root, out, "prepare", str(root), str(depth))
            if result.returncode:
                raise AssertionError(result.stderr)
            queue = [tuple(line.split()) for line in result.stdout.splitlines()]
            if queue != [tuple(map(str, slot)) for slot in zq.QUEUE]:
                raise AssertionError("Wrong evaluation order")
            with patch.object(zq.quality, "evaluate", evaluate):
                for slot in zq.QUEUE:
                    zq.score(out, *slot)
            cls.runs[depth] = root, out

    def test_staged_exports(self):
        for depth, (root, out) in self.runs.items():
            result = command(root, out, "export")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(result.stdout.splitlines()), 1)
            for name in (root.name, "sha256", "native", *zq.quality.PANEL):
                self.assertNotIn(name, result.stdout)
            q = json.loads(result.stdout)
            self.assertEqual(q["depth"], depth)
            self.assertEqual(q["quality_job"], 100)
            self.assertEqual(q["seeds"], list(range(5)))
            self.assertEqual(q["evaluations"], 30)
            self.assertEqual(q["checkpoints"], 6)
            self.assertEqual(q["targets"], 4)
            self.assertEqual(len(q["pairs"]), 3)
            for p, (a, b) in zip(q["pairs"], [(1, 2), (4, 3), (5, 6)], strict=True):
                self.assertEqual((p["bounded_job"], p["decoder_job"]), (a, b))
                self.assertAlmostEqual(p["selection"]["bounded"], (102 + a) / 1000)
                self.assertAlmostEqual(p["selection"]["delta"], (b - a) / 1000)
                self.assertAlmostEqual(p["rmsd"]["delta"], (b - a) / 1000)
                self.assertEqual([r["seed"] for r in p["per_seed"]], q["seeds"])
            self.assertAlmostEqual(q["variation"]["delta"]["median"], 0.001)
            self.assertFalse((root / "quality").exists())

    def test_reject_wrong_receipts(self):
        root, out = self.runs[8]
        slot = zq.folder(out, 1, "baseline", 0)
        for path, before, after in (
            (slot / "checked.json", '"quality_job": 100', '"quality_job": 101'),
            (slot / "scores.json", '"seed": 0', '"seed": false'),
            (slot / "scores.json", '"rasa": 10.0', '"rasa": 1.0'),
            (slot / "scores.json", '"rmsd": 0.101', '"rmsd": 0.5'),
            (out / "manifest.json", '"depth": 8', '"depth": 12'),
            (root / "comparison.json", '"clean":', '"extra": 1, "clean":'),
        ):
            with self.subTest(field=before), replaced(path, before, after):
                result = command(root, out, "export")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(root.name, result.stderr)

    def test_missing_and_extra(self):
        root, out = self.runs[12]
        original = zq.folder(out, 3, "candidate", 4) / "scores.json"
        extra = out / "scores.json"
        try:
            extra.write_bytes(original.read_bytes())
            self.assertNotEqual(command(root, out, "export").returncode, 0)
            extra.unlink()
            original.rename(out / "saved")
            self.assertNotEqual(command(root, out, "export").returncode, 0)
        finally:
            if (out / "saved").exists():
                (out / "saved").rename(original)

    def test_score_guards(self):
        root, out = self.runs[8]
        self.assertNotEqual(command(root, out, "prepare", str(root), "8").returncode, 0)
        with self.assertRaises(FileExistsError):
            zq.score(out, 1, "baseline", 0)
        with self.assertRaises(ValueError):
            zq.score(out, 1, "baseline", 5)
        with patch.dict(os.environ, RUNTIME="0"), self.assertRaises(ValueError):
            zq.score(out, 1, "baseline", 0)
        with self.assertRaises(ValueError):
            zq.campaign(out, "../repeat-12345678")

    def test_wrong_checkpoint_and_failed_score_restore(self):
        root, _ = self.runs[8]
        out = output(root.parent / "zip-eval-99999999")
        zq.prepare(out, root, 8)
        original = zq.quality.endpoint
        run = root / "baseline/runs/compare-cueq-384-1"
        with (
            replaced(run / "checkpoints/last.ckpt", "384", "768"),
            patch.object(zq.quality, "evaluate", evaluate),
            self.assertRaises(ValueError),
        ):
            zq.score(out, 1, "baseline", 0)
        with (
            patch.object(zq.quality, "evaluate", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            zq.score(out, 1, "candidate", 0)
        self.assertIs(original, zq.quality.endpoint)
        self.assertFalse(list(out.rglob("checked.json")))
