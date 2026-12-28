"""Exercise an independent extension without submitting a job."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import extend_seeds as ext
from scripts.openbind.profiling import suite


class TestExtendSeeds(unittest.TestCase):
    def test_pair_and_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repeat-Test0001"
            plan = dict(
                case="suite",
                matched_screen=True,
                candidate_backend="cueq",
                turbo_runtime=8399,
                arms=["native", "cueq", "candidate"],
                pairs=1,
                seeds=[0],
            )
            data = {arm: [dict(checkpoint=arm)] for arm in plan["arms"]}
            batch = root / "baseline/src/scripts/openbind/profiling/quality.sbatch"
            batch.parent.mkdir(parents=True)
            batch.write_bytes(Path(__file__).with_name("quality.sbatch").read_bytes())
            (root / "candidate").mkdir()

            def score(folder, arm, seed):
                out = folder / "quality" / arm / str(seed)
                out.mkdir(parents=True)
                row = dict(
                    arm=arm,
                    seed=seed,
                    checkpoint=arm,
                    dataset="fixture",
                    torch="test",
                    weights={"gdt_ts": 1},
                    targets={
                        k: dict(
                            gdt_ts=0.3 + (seed / 100 if arm == "candidate" else 0),
                            rmsd=1,
                        )
                        for k in suite.PANEL
                    },
                )
                (out / "scores.json").write_text(json.dumps(row))

            for arm in data:
                score(root, arm, 0)
            (root / "plan.json").write_text(json.dumps(plan))
            ref = root / "comparison.json"
            report = dict(
                plan=plan, timings=data, quality=suite.quality(root, plan, data)
            )
            ref.write_text(json.dumps(report))
            digest = ext.sha(ref)
            with self.assertRaises(ValueError):
                ext.prepare(root, "wrong")
            work = ext.prepare(root, digest)
            self.assertNotIn("--quality", (work / "quality.sbatch").read_text())
            self.assertEqual(
                (root / "baseline").resolve(), (work / "baseline").resolve()
            )
            (work / "id").write_text("101")
            for seed in range(1, 5):
                for arm in data:
                    score(work, arm, seed)
            with self.assertRaises(ValueError):
                ext.export(work)
            (work / "verified").touch()
            raw = ext.export(work)
            result = ext.analyze(root, raw)
            self.assertAlmostEqual(result["delta"], 0.02)
            self.assertEqual(ext.sha(ref), digest)
            self.assertFalse((root / "quality/candidate/1").exists())
            for key in ("checkpoint", "seed", "arm", "dataset"):
                changed = ext.export(work)
                changed["scores"][2][key] = "wrong"
                with self.assertRaises(ValueError):
                    ext.analyze(root, changed)
