"""Run 200 synthetic updates through both private delivery arms."""

import json
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks as blocks
from scripts.openbind.profiling import test_tpf_slot_pair as fixture
from scripts.openbind.profiling import tpf_slot_share_pair as pair


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(fixture, "prep", pair):
            fixture.PairTest.setUpClass.__func__(cls)
        for index, (folder, _) in enumerate(cls.arms):
            name = pair.base.pair.ENTRY
            shutil.copyfile(cls.folder / name, folder / "tools" / name)
            if index:
                for rank in range(8):
                    p = folder / f"rank-{rank}/slot-counts.json"
                    rows = json.loads(p.read_bytes())
                    for row in rows:
                        proof = row["proof"]
                        proof.update(
                            storage_rebindings=proof["copy_count"], copy_count=0
                        )
                    fixture.write(p, rows)

    def test_arms(self):
        data = fixture.PairTest.extract(self)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(data["original"]["coverage"]["storage_rebindings"], 0)
        trial = data["restore"]["coverage"]
        self.assertEqual(trial["copy_count"], 0)
        self.assertEqual(trial["restored"], 96000)
        self.assertEqual(trial["storage_rebindings"], 288000)
        blocks._delivery_coverage(data, blocks.SLOT)
        for target, change in (
            (data, dict(smoke_job=9668)),
            (data, dict(window_job=9672)),
            (trial, dict(storage_rebindings=287999)),
            (trial, dict(copy_count=1)),
            (trial, dict(copy_count=False)),
            (trial, dict(min_free_bytes=7 * 2**30)),
        ):
            with patch.dict(target, change), self.assertRaises(ValueError):
                blocks._delivery_coverage(data, blocks.SLOT)

    def test_diagnostics_and_gate(self):
        self.assertEqual(self.plan["slot_diagnostics"], [9675, 9677])
        self.assertEqual(self.plan["slot_files"][pair.TIMING], pair.share.TIMING)
        with (
            patch.object(pair.screen, "eligible", return_value=False),
            self.assertRaises(ValueError),
        ):
            pair.prior()
        with patch.object(pair, "WINDOW", "0" * 64), self.assertRaises(ValueError):
            pair.prior()
        with patch.object(subprocess, "run") as call, self.assertRaises(ValueError):
            pair.launch(self.folder, "worker-99", "submit")
        call.assert_not_called()
        cmd = [
            sys.executable,
            "-BS",
            "-c",
            "from scripts.openbind.profiling import tpf_slot_pair as p; "
            "p.preflight(p.Path.cwd(),p.Path.cwd().parents[1])",
        ]
        proc = subprocess.run(
            cmd,
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
