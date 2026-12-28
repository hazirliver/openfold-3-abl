"""Exercise two-seed reporting without accepting unbound seed-43 exports."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_seed_report as joint
from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import test_index_optimizer_seed_check as fixture
from scripts.openbind.profiling.test_graph_depth import write
from scripts.openbind.profiling.test_stack_seed_plain_clip import draws


def synthetic(root):
    """Reconcile archived indexing board values with synthetic clipping masks."""
    power = joint.power43
    with patch.object(fixture, "JOBS", power.JOBS):
        pair, blocks = fixture.fixture()
    arms = [pair[k] for k in joint.ROLES]
    runs = [draws(0), draws(1)]
    for arm, run in zip(arms, runs, strict=True):
        arm.update(receiver_pair.tails(run))
    pair["comparison"].update(
        mean_abs_mean_loss_delta=1 / 1600,
        max_abs_mean_loss_delta=1 / 8,
        mean_abs_rank_preclip_delta=51 / 1600,
        max_abs_rank_preclip_delta=29,
        mean_capped_norm_delta=0.0,
        worst_step=400,
        worst_mean_loss_delta=1 / 8,
        worst_step_largest_rank_delta=1.0,
    )
    masks = joint.clip42.summarize(arms, runs, joint.clip42.digest(pair))
    boards = card.read(card.ROOT / "group-index-batch-768-seed43-power.json")
    with power.adapter():
        header = power.first.prior.base._header(pair, blocks)
    matrix = header | dict(compiled=boards["control"], batched=boards["indexed"])
    for suffix, value in (
        ("pair", pair),
        ("pair-blocks", blocks),
        ("power", matrix),
        ("clip", masks),
    ):
        write(root / f"{power.STEM}-{suffix}.json", value)
    return joint.boards.digest(matrix), joint.clip42.digest(masks)


class Joint(unittest.TestCase):
    def setUp(self):
        root = self.root = Path(
            self.enterContext(tempfile.TemporaryDirectory())
        ).resolve()
        for spec in (card.INDEX_OPTIMIZER, card.INDEX_ADDS):
            for name in (
                spec.quality,
                f"{spec.timing}.json",
                f"{spec.timing}-blocks.json",
            ):
                shutil.copyfile(card.ROOT / name, root / name)
        for suffix in ("power", "clip"):
            name = f"{joint.power42.STEM}-{suffix}.json"
            shutil.copyfile(card.ROOT / name, root / name)
        allocations = card.allocations(card.ROOT)
        self.jobs = [allocations[j] for j in joint.power42.JOBS]
        self.jobs += [
            dict(job=j, ranks=8, elapsed_s=s) for j, s in ((10041, 2310), (10042, 2348))
        ]
        write(root / card.ALLOCATIONS, dict(version=1, jobs=self.jobs))
        matrix, masks = synthetic(root)
        self.enterContext(patch.object(joint.power43, "MATRIX", matrix))
        self.enterContext(patch.object(joint.clip43, "PIN", masks))

    def test_signed_and_pooled(self):
        old = card.ROOT
        text = joint.report(self.root)
        self.assertEqual(old, card.ROOT)
        self.assertNotIn("Giving both training seeds equal weight", text)
        for token in (
            "1,631,544 timed valid tokens",
            "465.6 → 476.9 valid tokens/s (+2.41%)",
            "+2.28% throughput over all 400 updates",
            "+2.00% over both complete allocations",
            "10012 → 10013",
            "+244.0 | +2.67%",
            "10042 → 10041",
            "+213.6 | +2.17%",
            "batched arm ran first on seed 43",
            "2202 → 2151 | +2.37% | +51",
            "2348 → 2310 | +1.65% | +38",
            "−0.29% (−27.5 ms saved/update)",
            "−0.000223 in selection",
            "91.87 → 92.81 | +0.94 | 503.8 → 513.9 | +10.1",
            "Both | 91.56 → 92.58 | +1.02 | 501.5 → 510.7 | +9.3",
            "72.0 → 73.4",
            "100% active and ≥630 W",
            "4 → 5 draws",
            "clipped 2 in common and disagreed on 5",
            "−0.000141 | 2/5 | −0.000578 to +0.000156 | −0.015309",
            "| 43 | Pending |",
        ):
            self.assertIn(token, text)
        self.assertNotIn(joint.power43.CAMPAIGN, text)
        self.assertNotIn(str(self.root), text)

    def test_full_slowdown(self):
        self.jobs[-2]["elapsed_s"] = 2400
        write(self.root / card.ALLOCATIONS, dict(version=1, jobs=self.jobs))
        text = joint.report(self.root)
        self.assertIn("2348 → 2400 | −2.17% | −52", text)
        self.assertIn("| Missed |", text)
        self.assertIn("| Met |", text)
        self.assertIn("−0.02% over both complete allocations", text)
        write(self.root / card.ALLOCATIONS, dict(version=1, jobs=self.jobs[:-1]))
        with self.assertRaises(ValueError):
            joint.report(self.root)

    def test_optional_panel(self):
        panel = card.read(self.root / card.INDEX_OPTIMIZER.quality)
        panel.update(joint.panel43.HEADER, quality_job=12520)
        panel["pairs"][0].update(compiled_job=10042, batched_job=10041)
        path = self.root / card.SEED_INDEX_OPTIMIZER.quality
        write(path, panel)
        with patch.dict(joint.PANELS):
            joint.PANELS.pop(joint.panel43.JOBS, None)
            with self.assertRaises(ValueError):
                joint.report(self.root)
        digest = joint.boards.digest(panel)
        for job, stamp in ((12521, digest), (12520, "0" * 64)):
            with (
                self.subTest(job=job, stamp=stamp),
                patch.dict(joint.PANELS, {joint.panel43.JOBS: (job, stamp)}),
                self.assertRaises(ValueError),
            ):
                joint.report(self.root)
        self.enterContext(
            patch.dict(joint.PANELS, {joint.panel43.JOBS: (12520, digest)})
        )
        with patch.object(
            joint.panel43, "validate", wraps=joint.panel43.validate
        ) as check:
            text = joint.report(self.root)
        check.assert_called_once()
        self.assertIn("[12520](index-optimizer-seed43-768-quality.json)", text)
        self.assertIn("mean selection change was **−0.000141**", text)
        self.assertIn("from both pairs in turn gives −0.000578 to +0.000156", text)
        self.assertNotIn("Pending", text)
        write(path, panel | dict(trial_first=False))
        with self.assertRaises(ValueError):
            joint.report(self.root)

    def test_unbound_exports(self):
        for module, pin in (
            (joint.power42, "MATRIX"),
            (joint.power43, "MATRIX"),
            (joint.clip42, "PIN"),
            (joint.clip43, "PIN"),
        ):
            with (
                self.subTest(module=module.__name__),
                patch.object(module, pin, ""),
                self.assertRaises(ValueError),
            ):
                joint.report(self.root)


if __name__ == "__main__":
    unittest.main()
