"""Check the control-first repeat using only disposable scheduler fixtures."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import test_tpf_dual_seed as prior
from scripts.openbind.profiling import tpf_overlap_seed as trial
from scripts.openbind.profiling import tpf_overlap_seed_stage as stage


class Qualification(unittest.TestCase):
    def test_archive(self):
        trial.qualify()
        first = trial.qualified_timing(card.ROOT)
        self.assertEqual(first["tiles"]["job"], 10057)
        with patch.dict(trial.PINS, clock="0" * 64), self.assertRaises(ValueError):
            trial.qualified_timing(card.ROOT)
        with patch.dict(trial.PINS):
            trial.PINS.pop("quality", None)
            with self.assertRaises(ValueError):
                trial.qualify()
        stale = card.read(card.ROOT / card.DUAL.quality)
        stale.update(quality_job=10059)
        stale["pairs"][0].update(original_job=10058, tiles_job=10057)
        with self.assertRaises(ValueError):
            trial.panel.validate(stale, first, 10059)

    def test_control_first(self):
        with patch.object(prior, "JOBS", (11001, 11002)):
            data = prior.fixture()
        self.assertIs(trial.validate(data, 11001, 11002), data)
        for jobs in ((10059, 11002), (11001.0, 11002), (11002, 11001)):
            with self.assertRaises(ValueError):
                trial.validate(data, *jobs)
        data["tiles"]["coverage"]["recycles"] -= 1
        with self.assertRaises(ValueError):
            trial.validate(data, 11001, 11002)

    def test_preflight_precedes_transport(self):
        with (
            patch.object(trial, "qualify", side_effect=ValueError),
            patch.object(stage.dual.repeat, "run_repeat") as transport,
        ):
            for mode in ("check", "submit"):
                with self.assertRaises(ValueError):
                    trial.run("worker-1", mode)
            transport.assert_not_called()

    def test_scorecard_and_clipping(self):
        from scripts.openbind.profiling import stack_clip_check as clips
        from scripts.openbind.profiling import test_hopper_scorecard as receipts

        spec = card.SEED_OVERLAP._replace(jobs=(11001, 11002))
        with (
            patch.object(card, "SEED_OVERLAP", spec),
            patch.object(card, "BLOCK_PAIRS", (*card.BLOCK_PAIRS, spec)),
            patch.dict(clips.FIRST, {spec: card.OVERLAP}),
        ):
            data, scores = receipts.block_pair_receipts(card.ROOT, spec)
            card.timing(spec, 768, data)
            card.panel(spec, 768, scores)
            row = card.read(card.ROOT / f"{card.SEED_DUAL.panel}-clip.json")
            actual = card.read(card.ROOT / f"{card.SEED_DUAL.timing}.json")
            actual.update(reference_job=spec.jobs[0])
            actual["original"].update(job=spec.jobs[0])
            actual["tiles"].update(job=spec.jobs[1])
            row.update(left=spec.jobs[0], right=spec.jobs[1])
            card.timing(spec, 768, actual)
            with patch.object(clips, "timing", return_value=actual):
                self.assertIs(clips.check(spec, row), row)
                with self.assertRaises(ValueError):
                    clips.check(spec, row | dict(left=spec.jobs[1]))


class Launcher(prior.Launcher):
    @classmethod
    def setUpClass(cls):
        original = stage.dual._stage

        def prepare(root, parent, digest):
            plan = original(root, parent, digest)
            (pins,) = {
                stage._side(root, side, plan) for side in ("baseline", "candidate")
            }
            plan["joint_rank_sha256"], helpers = pins
            for side in ("baseline", "candidate"):
                plan["manifests"][side + "/helpers"] = helpers
            (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            return plan

        with patch.object(stage.dual, "_stage", prepare):
            super().setUpClass()
