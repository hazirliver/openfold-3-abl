"""Rehearse full paired normalization accounting against synthetic metrics."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import bias_norm_pair_prepare as prep
from scripts.openbind.profiling import bias_norm_timing as timing
from scripts.openbind.profiling import paired_blocks as blocks
from scripts.openbind.profiling import test_tpf_slot_pair as fixture


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the independent delivery and replay fixtures, changing only
        # the candidate entry, role names and per-site evidence.
        old = fixture.arm

        def arm(root, ref, key, job, seconds):
            folder, run = old(root, ref, key, job, seconds)
            mode = key.removeprefix("candidate-norm-")
            entry = folder / "tools" / prep.ENTRY
            shutil.copyfile(cls.folder / prep.ENTRY, entry)
            (folder / "job").write_text(
                f"exec python scripts/openbind/profiling/{prep.ENTRY}\n"
            )
            for r in range(8):
                rows = [
                    dict(rank=r, step=i, proof=timing._counts(mode, int(n)))
                    for i, n in enumerate(fixture.SCHEDULES[42], 201)
                ]
                fixture.write(folder / f"rank-{r}/norm-counts.json", rows)
            return folder, run

        with (
            patch.object(fixture, "prep", prep),
            patch.object(fixture, "arm", arm),
            patch.object(fixture.pair, "KEYS", prep.KEYS),
        ):
            fixture.PairTest.setUpClass.__func__(cls)

    def test_counts(self):
        script = fixture.EXTRACT.replace("tpf_slot_pair", "bias_norm_pair")
        with patch.object(fixture, "EXTRACT", script):
            data = fixture.PairTest.extract(self)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(data["smoke_job"], prep.DIAGNOSTIC[0])
        self.assertEqual(data["comparison"]["speedup"], 1.25)
        for i, mode in enumerate(timing.MODES):
            proof = data[mode]["coverage"]
            self.assertEqual(proof["backward"], 76800)
            self.assertEqual(proof[timing.MODES[1 - i]], 0)
            self.assertEqual(proof[mode], 153600 + proof["no_grad"])
        blocks._delivery_coverage(data, blocks.HEAD)
        for field in ("backward", "direct", "recycles", "rank_updates"):
            counts = data["direct"]["coverage"]
            counts[field] -= 1
            with self.assertRaises(ValueError):
                blocks._delivery_coverage(data, blocks.HEAD)
            counts[field] += 1
        path = self.arms[1][0] / "rank-1/norm-counts.json"
        text = path.read_text()
        try:
            rows = json.loads(text)
            rows[0]["proof"]["direct"] -= 1
            fixture.write(path, rows)
            self.assertNotEqual(self.verify(script).returncode, 0)
        finally:
            path.write_text(text)

    def verify(self, script):
        return subprocess.run(
            [sys.executable, "-BS", "-c", script],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            text=True,
            capture_output=True,
        )

    def test_stage(self):
        self.assertEqual(self.plan["case"], "bias-norm-pair")
        self.assertEqual(self.plan["norm_timing_sha256"], prep.TIMING)
        self.assertEqual(self.plan["norm_smoke_job"], prep.DIAGNOSTIC[0])
        script = (
            "from scripts.openbind.profiling import bias_norm_pair as p; "
            "p.preflight(p.Path.cwd(),p.Path.cwd().parents[1])"
        )
        self.assertNotEqual(self.verify(script).returncode, 0)
        with patch.object(prep, "UPSTREAM", "0" * 64), self.assertRaises(ValueError):
            prep.prior()
        with patch.object(subprocess, "run") as call, self.assertRaises(ValueError):
            prep.run("worker-99", "submit")
        call.assert_not_called()
