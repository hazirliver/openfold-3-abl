"""Synthetic clock, provenance and stdin checks. No scheduler is used."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import run as invoke
from unittest.mock import patch

from scripts.openbind.profiling import job_boundaries as reader
from scripts.openbind.profiling.test_job_overhead import (
    PAIR,
    fixture,
    observations,
    write,
)


def stamp(path, when):
    os.utime(path, (0, when), follow_symlinks=False)


def campaign(root, jobs=PAIR, case="bmm-pair", nodes=1, crop=768):
    folders, runs, accounting = fixture(root, jobs, case, nodes, crop)
    world = nodes * 8
    for i, (folder, run, request) in enumerate(zip(folders, runs, jobs)):
        sensors = observations(root, run, request, shift=i)
        link = run / "checkpoints/last.ckpt"
        target = link.stat().st_mtime
        stamp(link, target + 1)
        (run / "metrics").mkdir()
        for r in range(world):
            data = json.loads((sensors / f"gpu-{r:05d}.json").read_bytes())
            times = [t for _, t in data["bounds"]]
            rows = [
                dict(
                    event="start",
                    step=200,
                    epoch=1,
                    world_size=world,
                    device_assignment=data["device"],
                )
            ]
            rows.extend(
                dict(
                    event="update",
                    step=step + 200,
                    local_step=step,
                    epoch=1,
                    seconds=times[step] - times[step - 1],
                    elapsed_seconds=times[step] - times[0] + r / 1000,
                    finite=True,
                )
                for step in range(1, 201)
            )
            rows += [
                dict(
                    event="epoch_end",
                    epoch=1,
                    step=400,
                    timed_updates=180,
                    timed_seconds=times[-1] - times[20],
                ),
                dict(event="end", step=400),
            ]
            path = run / f"metrics/rank-{r:05d}.jsonl"
            path.write_text("".join(json.dumps(dict(rank=r, **e)) + "\n" for e in rows))
            stamp(path, target + 2 + r / 8)
            if case in ("bmm-pair", "receiver-pair"):
                snapshot = folder / f"rank-{r}/resource-check.json"
                snapshot.parent.mkdir()
                write(
                    snapshot,
                    [
                        dict(
                            step=s,
                            fds=5,
                            fd_limit=100,
                            shared_free=30,
                            shared_total=100,
                            peak_kib=10,
                        )
                        for s in (201, 220, 400)
                    ],
                )
                stamp(snapshot, target + 5 - r / 8)
    return folders, runs, "".join(accounting)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folders, runs, self.records = campaign(self.root)
        self.snapshot = folders[0] / "rank-2/resource-check.json"
        self.metrics = runs[0] / "metrics/rank-00002.jsonl"
        self.link = runs[0] / "checkpoints/last.ckpt"
        self.command = self.enterContext(
            patch.object(reader.overhead.subprocess, "run")
        )
        self.command.return_value.stdout = self.records

    def test_last_writers_and_reconciliation(self):
        rows = reader.extract(self.root, PAIR[::-1])["jobs"]
        self.assertEqual([row["job"] for row in rows], [9410, 9409])
        for row in rows:
            b = row["boundaries"]
            self.assertEqual((b["ordered"], b["within_resolution"]), (1, 1))
            self.assertEqual(b["snapshots"], 8)
            self.assertAlmostEqual(b["min_train_start_to_epoch_s"], 0)
            self.assertAlmostEqual(b["max_train_start_to_epoch_s"], 0.007)
            self.assertEqual(b["checkpoint_to_link_s"], 1)
            self.assertEqual(b["link_to_metrics_s"], 1.875)
            self.assertEqual(b["metrics_skew_s"], 0.875)
            self.assertEqual(b["metrics_to_snapshot_s"], 2.125)
            self.assertEqual(b["snapshot_to_srun_end_s"], 4)
            self.assertEqual(b["snapshot_skew_s"], 0.875)
            self.assertEqual(
                b["checkpoint_to_link_s"]
                + b["link_to_metrics_s"]
                + b["metrics_to_srun_end_s"],
                row["observation"]["approx_checkpoint_to_rank_end_s"],
            )

    def test_two_hosts_without_snapshots(self):
        jobs = (("baseline", "clean-1", 9392), ("candidate", "clean-1", 9393))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, records = campaign(root, jobs, "S01", 2, 384)
            self.command.return_value.stdout = records
            for row in reader.extract(root, jobs)["jobs"]:
                b = row["boundaries"]
                self.assertEqual(b["snapshots"], 0)
                self.assertNotIn("snapshot_to_srun_end_s", b)
                self.assertAlmostEqual(b["max_train_start_to_epoch_s"], 0.015)
                self.assertEqual(b["metrics_to_srun_end_s"], 5.125)

    def test_signed_mtime_deltas_and_validity(self):
        checkpoint = self.link.stat().st_mtime
        stamp(self.link, checkpoint - 0.25)
        b = reader.extract(self.root, PAIR)["jobs"][0]["boundaries"]
        self.assertEqual(b["checkpoint_to_link_s"], -0.25)
        self.assertEqual((b["ordered"], b["within_resolution"]), (0, 1))
        stamp(self.link, checkpoint + 1)
        # A single rank is out of order even though the maxima look valid.
        stamp(self.snapshot, checkpoint)
        b = reader.extract(self.root, PAIR)["jobs"][0]["boundaries"]
        self.assertGreater(b["metrics_to_snapshot_s"], 0)
        self.assertEqual((b["ordered"], b["within_resolution"]), (0, 0))

    def test_bad_files_and_coverage(self):
        for path, a, b in (
            (self.metrics, '"event": "end"', '"event": "error"'),
            (self.metrics, '"step": 203', '"step": 202'),
            (self.metrics, '"seconds": 82.', '"seconds": 81.'),
            (self.metrics, '"elapsed_seconds": 82.', '"elapsed_seconds": 84.'),
            (self.snapshot, '"step": 400', '"step": 244'),
        ):
            text = path.read_text()
            self.assertIn(a, text)
            path.write_text(text.replace(a, b))
            with self.subTest(key=a), self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)
            path.write_text(text)
        for path in (self.metrics, self.snapshot):
            other = path.with_name("copy")
            path.rename(other)
            with self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)
            path.symlink_to(other)
            with self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)
            path.unlink()
            other.rename(path)
        self.link.unlink()
        self.link.write_text("not a publication link")
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR)

    def test_only_requested_complete_groups(self):
        for jobs in (PAIR[:1], PAIR + PAIR, [("candidate", "unknown", 9999)]):
            with self.assertRaises(ValueError):
                reader.extract(self.root, jobs)
        self.command.assert_not_called()

    def test_local_emit_then_stdin(self):
        emitted = invoke(
            [sys.executable, "-BS", reader.__file__, "--emit-reader"],
            capture_output=True,
            text=True,
            check=True,
        )
        fake = (
            "import subprocess\nfrom types import SimpleNamespace\n"
            f"subprocess.run=lambda *a,**k: SimpleNamespace(stdout={self.records!r})\n"
        )
        args = [str(arg) for job in PAIR for arg in job]
        for valid in (True, False):
            if not valid:
                self.metrics.write_text("private identifiers")
            result = invoke(
                [sys.executable, "-BS", "-", *args],
                input=fake + emitted.stdout,
                cwd=self.root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode == 0, valid, result.stderr)
            self.assertNotIn(str(self.root), result.stdout + result.stderr)
            self.assertNotIn("private", result.stdout + result.stderr)
            if valid:
                self.assertEqual(
                    json.loads(result.stdout), reader.extract(self.root, PAIR)
                )
            else:
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
