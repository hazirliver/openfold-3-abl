"""Recheck public receipts and pending end states with synthetic score panels."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_gc_endpoints as panel
from scripts.openbind.profiling.test_zip_panel import example

REUSE, REVERSE, FREEZE, FREEZE_REVERSE = panel.STUDIES[-4:]


def scores(study):
    data = example()["gc-clean"]
    data["quality_job"] = study.quality or 9701
    pair = data["pairs"][0]
    pair.update(control_job=study.control, scheduled_job=study.trial)
    if study.kind == "Freeze":
        data["gc_freeze_384"] = True
    else:
        for k in ("gc_clean", "background_delivery", "gc_schedule"):
            del data[k]
        data.update(**panel.REUSE, matched_samples=1600)
        if study == REVERSE:
            data["reuse_first"] = True
        pair["reuse_job"] = pair.pop("scheduled_job")
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row["reuse"] = row.pop("scheduled")
    return data


class Endpoints(unittest.TestCase):
    def test_existing_results(self):
        rows = panel.summarize()
        self.assertEqual(
            [r["jobs"] for r in rows], [[s.control, s.trial] for s in panel.STUDIES]
        )
        scheduled, other, retain, reverse, reuse, _, freeze, _ = rows
        self.assertAlmostEqual(scheduled["timing"]["saved_ms"], 84.084, places=3)
        self.assertEqual(other["blocks"]["faster"], 10)
        self.assertEqual(retain["timing"]["trial"]["clips"], 7)
        self.assertEqual(reverse["timing"]["trial"]["clips"], 4)
        self.assertAlmostEqual(reuse["timing"]["saved_ms"], 57.579, places=3)
        self.assertAlmostEqual(freeze["timing"]["saved_ms"], 35.731, places=3)
        self.assertEqual(freeze["timing"]["trial"]["extra_gen2"], 448)
        self.assertIn("0.001478", panel.render(rows))
        proc = subprocess.run(
            [sys.executable, "-BS", panel.__file__, "--json"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), rows)
        self.assertNotIn("sha256", proc.stdout)
        self.assertNotIn(str(panel.ROOT), proc.stdout)

    def test_evaluator_sensitivity(self):
        forward, reverse, freeze, other = panel.summarize()[-4:]
        self.assertEqual(reverse["endpoint"]["quality_job"], 9636)
        for row in (forward, reverse):
            low, high = row["endpoint"]["selection_omit_one"]
            self.assertLess(low, 0)
            self.assertGreater(high, 0)
            self.assertGreater(row["endpoint"]["rmsd_delta"], 0)
        self.assertEqual(other["endpoint"]["quality_job"], 9671)
        for row in (freeze, other):
            self.assertGreater(row["endpoint"]["selection_omit_one"][0], 0)
            self.assertLess(row["endpoint"]["rmsd_delta"], 0)

    def test_pending_is_explicit(self):
        read = panel._read

        def pending(root, name, *, optional=False):
            return None if optional else read(root, name)

        studies = (*panel.STUDIES[:-1], FREEZE_REVERSE._replace(quality=None))
        with (
            patch.object(panel, "_read", pending),
            patch.object(panel, "STUDIES", studies),
        ):
            rows = panel.summarize()
        self.assertIsNone(rows[-1]["timing"])
        self.assertIsNone(rows[-1]["blocks"])
        self.assertIsNone(rows[-1]["endpoint"])
        self.assertIn("9650 → 9649 | pending", panel.render(rows))
        self.assertIsNotNone(rows[-2]["timing"])

    def test_future_panels(self):
        old = dict(panel.zip_panel.PANELS)
        for s in (REUSE, REVERSE, FREEZE, FREEZE_REVERSE):
            with self.subTest(study=s.name):
                record = scores(s)
                point = panel._endpoint(s, record)
                self.assertEqual(point["quality_job"], s.quality or 9701)
                self.assertEqual(point["rmsd_delta"], -0.125)
                self.assertEqual(panel.zip_panel.PANELS, old)
                bad = scores(s)
                bad["pairs"][0]["per_seed"][2]["delta"] = 1.0
                with self.assertRaises(ValueError):
                    panel._endpoint(s, bad)
                bad = scores(s)
                bad["pairs"][0]["control_job"] = s.trial
                with self.assertRaises(ValueError):
                    panel._endpoint(s, bad)
        with self.assertRaises(ValueError):
            panel._endpoint(REUSE, scores(REUSE) | dict(quality_job=9633))
        for s, flag in (
            (REUSE, "reuse_gc"),
            (REVERSE, "reuse_first"),
            (FREEZE, "gc_freeze_384"),
        ):
            bad = scores(s)
            del bad[flag]
            with self.assertRaises(ValueError):
                panel._endpoint(s, bad)

    def test_reverse_role_order(self):
        pair = panel._read(panel.ROOT, REUSE.name)
        pair["baseline"]["job"] = 9632
        pair["candidate"]["job"] = 9631
        with self.assertRaises(ValueError):
            panel._timing(REVERSE, pair, None)
        pair["reuse_first"] = True
        self.assertEqual(panel._timing(REVERSE, pair, None)["trial"]["job"], 9631)
        b = panel._read(panel.ROOT, REUSE.name + "-blocks")
        with self.assertRaises(ValueError):
            panel.paired_blocks.verify(b, pair)
        b["jobs"] = [9632, 9631]
        panel.paired_blocks.verify(b, pair)
        b["rank_seconds"][0][0][0] += 1
        with self.assertRaises(ValueError):
            panel.paired_blocks.verify(b, pair)

    def test_timing_and_coverage(self):
        cases = (
            (REUSE, ("candidate", "preparations"), 1599),
            (REUSE, ("baseline", "first_batch_preparations"), True),
            (REUSE, ("candidate", "receiver", "timed", "deliveries"), 1439),
            (REUSE, ("baseline", "gen2", "explicit"), 16),
            (REUSE, ("comparison", "seconds_saved_per_update"), 0),
            (FREEZE, ("scheduled", "gc_boundaries", 7, -1, "after"), 3),
            (FREEZE, ("control", "gen2", "total"), 129),
            (FREEZE, ("control", "preclip", "count"), 1440),
            (panel.STUDIES[2], ("candidate", "retained_blocks"), 0),
        )
        for s, path, value in cases:
            with self.subTest(study=s.name, path=path):
                pair = panel._read(panel.ROOT, s.name)
                row = pair
                for k in path[:-1]:
                    row = row[k]
                row[path[-1]] = value
                with self.assertRaises(ValueError):
                    panel._timing(s, pair, pair.get("candidate_traffic_per_run"))

    def test_optional_archive_must_be_valid(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        f = root / "zip-pending.json"
        self.assertIsNone(panel._read(root, "pending", optional=True))
        f.write_text('{"n":1,"n":2}')
        with self.assertRaises(ValueError):
            panel._read(root, "pending", optional=True)
        (root / "zip-alias.json").symlink_to(root / "missing.json")
        with self.assertRaises(ValueError):
            panel._read(root, "alias", optional=True)
