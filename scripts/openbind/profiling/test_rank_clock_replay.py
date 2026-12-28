"""Exercise the tiny replay entrypoint and export without framework imports."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import patch

import scripts.openbind
from scripts.openbind.profiling import rank_clock
from scripts.openbind.profiling import rank_clock_replay as replay
from scripts.openbind.profiling.test_rank_clock import example, fake


class ReplayClockTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "private-clocks"
        self.folder.mkdir(mode=0o700)
        self.config = self.root / "private-run" / "runner.yaml"
        self.config.parent.mkdir()
        self.config.write_text("private")
        self.enterContext(patch.dict(os.environ, OF3_CLOCK=str(self.folder)))

    def receipt(self, rank):
        return self.folder / f"rank-{rank}" / "rank-clock.json"

    def invoke(self, rank, fail=None):
        pilot, targets, calls = fake(rank, stop=10, fail=fail)

        def main(path):
            self.assertEqual(path, self.config)
            self.assertFalse(self.receipt(rank).exists())
            pilot._configure_torch_backend()
            runner = targets[0]()
            _ = runner.lightning_module
            runner.setup()
            runner.trainer.fit(runner.lightning_module)
            self.assertFalse(self.receipt(rank).exists())

        pilot.main = main
        with (
            patch.object(scripts.openbind, "pilot_rank", pilot, create=True),
            patch.object(rank_clock, "_imports", return_value=targets),
            patch.object(rank_clock, "perf_counter_ns", side_effect=count(10**15, 73)),
            patch.dict(os.environ, SLURM_PROCID=str(rank)),
            patch.object(sys, "argv", ["rank_clock_replay", str(self.config)]),
        ):
            replay.main()
        return calls

    def write(self):
        rows = []
        for rank in range(8):
            row = example(rank, stop=10)
            row["phases_ns"]["epoch"] += 10000 * rank
            row["phases_ns"]["backend"] += 100 * (7 - rank)
            row["elapsed_ns"] = sum(row["phases_ns"].values())
            path = self.receipt(rank)
            path.parent.mkdir()
            path.write_text(json.dumps(row))
            rows.append(row)
        return rows

    def cli(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-m", replay.__name__, "--export"],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(OF3_CLOCK=str(self.folder)),
            text=True,
            capture_output=True,
        )

    def test_real_observer_brackets_fake_pilot_once(self):
        for rank in range(8):
            calls = self.invoke(rank)
            self.assertEqual(calls.count("backend"), 1)
            self.assertEqual(calls.count("teardown"), 1)
            self.assertEqual(calls.count("write"), int(rank == 0))
            self.assertEqual(
                json.loads(self.receipt(rank).read_bytes()), example(rank, stop=10)
            )
        self.assertEqual(len(rank_clock.read(self.folder, 8, stop=10)), 8)
        self.assertEqual(list(self.config.parent.iterdir()), [self.config])
        with self.assertRaises(FileExistsError):
            self.invoke(0)

    def test_failure_and_invalid_order_do_not_publish(self):
        with self.assertRaises(OSError):
            self.invoke(0, fail="commit")
        with self.assertRaises(ValueError):
            self.invoke(1, fail="link")
        self.assertFalse(self.receipt(0).exists())
        self.assertFalse(self.receipt(1).exists())

    def test_reject_wrong_directory_or_rank_before_pilot(self):
        alias = self.root / "alias"
        alias.symlink_to(self.folder)
        inside = self.config.parent / "inside"
        inside.mkdir()
        for folder in (inside, self.root, alias, Path("."), self.root / "missing"):
            with (
                patch.dict(os.environ, OF3_CLOCK=str(folder), SLURM_PROCID="0"),
                self.assertRaises(ValueError),
            ):
                replay.run(self.config)
        with patch.dict(os.environ, SLURM_PROCID="8"), self.assertRaises(ValueError):
            replay.run(self.config)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_export_uses_rankwise_bounds_and_only_rank_zero_writes(self):
        rows = self.write()
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private", result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["ranks"], rows)
        self.assertEqual((data["world"], data["start"], data["stop"]), (8, 5, 10))
        self.assertEqual(data["elapsed_ns"]["max"], rows[-1]["elapsed_ns"])
        outside = [r["elapsed_ns"] - r["phases_ns"]["epoch"] for r in rows]
        self.assertEqual(
            data["outside_epoch_ns"], dict(min=min(outside), max=max(outside))
        )
        self.assertEqual(set(data["phases_ns"]), set(rank_clock.PHASES))
        for key in ("write", "commit"):
            value = rows[0]["details_ns"][key]
            self.assertEqual(data["details_ns"][key], dict(min=value, max=value))

    def test_missing_foreign_or_extra_data_rejected_without_disclosure(self):
        rows = self.write()
        path = self.receipt(4)
        path.unlink()
        with self.assertRaises(ValueError):
            replay.export(self.folder)
        path.write_text(json.dumps(example(4, stop=400)))
        with self.assertRaises(ValueError):
            replay.export(self.folder)
        path.write_text(json.dumps(dict(rows[4], host="private-host")))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertEqual(result.stderr.strip(), "Invalid replay clocks")


if __name__ == "__main__":
    unittest.main()
