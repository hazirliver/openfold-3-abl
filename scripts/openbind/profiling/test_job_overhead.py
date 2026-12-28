"""Offline checks for the private UTC markers and mocked Slurm accounting."""

import calendar
import hashlib
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from subprocess import run as invoke
from unittest.mock import patch

from scripts.openbind.profiling import job_overhead as reader

PAIR = (("candidate", "candidate-stock", 9409), ("candidate", "candidate-pack", 9410))


def write(path, data):
    path.write_text(json.dumps(data))


def fixture(root, jobs=PAIR, case="bmm-pair", nodes=1, crop=768):
    backend = "turbo" if crop == 768 else "cueq"
    plan = dict(
        case=case,
        nodes=nodes,
        per_node=8,
        crop=crop,
        rank=0,
        first=233,
        last=237,
        observe=1,
        stop=244 if case == "suite" else 400,
        backend="native" if case == "suite" else backend,
        candidate_backend=backend,
        jobs=[[role, key, "off"] for role, key, _ in jobs],
    )
    write(root / "plan.json", plan)
    ledger = "".join(f"{side} {key} {job}\n" for side, key, job in jobs)
    if case == "suite":
        ledger += "analysis timing 9901\nanalysis quality 9902\n"
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(ledger)
    accounting, folders, runs = [], [], []
    for i, (role, key, job) in enumerate(jobs):
        arm = key.split("-")[0] if case == "suite" and role == "baseline" else backend
        side = root / role
        folder = side / f"{arm}-{crop}-off.{job:08d}"
        run = side / "runs" / f"compare-{arm}-{crop}-{job}"
        folders.append(folder)
        runs.append(run)
        folder.mkdir(parents=True)
        run.mkdir(parents=True)
        (side / "plan").mkdir(exist_ok=True)
        (side / "plan" / key).write_text(f"{folder}\n")
        (folder / "config").write_text(f"{arm} {crop} off 232 238 400 0\n")
        (folder / "id").write_text(f"{job}\n")
        (folder / "run").write_text(f"{run}\n")
        (folder / "verified").touch()
        world = 8 * nodes
        write(
            folder / "audit.json",
            dict(matches=[dict(run=run.name, epoch=1, matched_samples=200 * world)]),
        )
        write(
            run / "verified.json", dict(global_step=400, next_epoch=2, sha256="a" * 64)
        )
        write(
            run / "summary.json",
            dict(
                run=run.name,
                complete=True,
                finite=True,
                updates=200,
                timed_updates=180,
                start_step=200,
                end_step=400,
                world_size=world,
                distinct_devices=world,
                crops=200 * world,
                first_update_seconds=82,
                warmup_seconds=210.06,
                timed_seconds=1800,
                seconds_per_update=10,
                all_updates_seconds=2010.02,
            ),
        )
        base = datetime(2026, 12, 25, 23, 58) + timedelta(hours=i)
        times = [
            (base + timedelta(seconds=t)).isoformat()
            for t in (0, 54, 61, 2220, 2280, 2300)
        ]
        start, a, b, c, d, end = times
        accounting.append(f"{job}|COMPLETED|0:0|{start}|{end}|2300\n")
        (folder / "job.log").write_text(
            f"Starting compare {arm} {crop} on {world} GPU(s) in {run}\n"
            f"{a}Z\nprivate identifiers\n{b}Z\n0: {d}Z\n{c}Z\n"
            "Checking the full checkpoint after 400 updates\n"
            f"Verified compare {arm} {crop}\n{d}Z\n"
        )
    return folders, runs, accounting


def observations(root, run, request, shift=0):
    role, key, job = request
    directory = (
        root / "observations" / (f"{role}-{key}" if key.startswith("clean-") else key)
    )
    directory.mkdir(parents=True)
    summary = json.loads((run / "summary.json").read_bytes())
    devices = [f"{i:064x}" for i in range(summary["world_size"])]
    summary["provenance"] = dict(
        placement=hashlib.sha256(json.dumps(devices).encode()).hexdigest()
    )
    write(run / "summary.json", summary)
    base = datetime(2026, 12, 25, 23, 58) + timedelta(hours=shift)
    rank_start = calendar.timegm(base.timetuple()) + 61
    for rank, device in enumerate(devices):
        node, local = divmod(rank, 8)
        # Independent monotonic origins across hosts. Different ranks provide
        # the maxima of warmup (0) and complete trainer duration (1).
        start = 1000 + node * 12345 + rank / 100
        warm = 210.06 if rank == 0 else 210.02 if rank == 1 else 210.0
        total = 2010.02 if rank == 1 else 2010
        steps = [0] + [82 + (warm - 82) * i / 19 for i in range(20)]
        steps += [warm + (total - warm) * i / 180 for i in range(1, 181)]
        ticks = [start - 0.1 + i * 5 for i in range(403)] + [start + total + 0.25]
        path = directory / f"gpu-{rank:05d}.json"
        write(
            path,
            dict(
                job=str(job),
                rank=rank,
                node=node,
                local=local,
                device=device,
                bounds=[[i, start + t] for i, t in enumerate(steps, 200)],
                samples=[dict(t=t) for t in ticks],
            ),
        )
        os.utime(path, (0, rank_start + 130 + rank / 100 + total + 0.25))
    folder = run / "checkpoints"
    folder.mkdir()
    epoch = folder / "epoch=1.ckpt"
    epoch.write_bytes(b"x")
    os.utime(epoch, (0, rank_start + 2150))
    (folder / "last.ckpt").symlink_to(epoch.name)
    return directory


class OverheadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folders, self.runs, self.records = fixture(self.root)
        self.command = self.enterContext(patch.object(reader.subprocess, "run"))
        self.command.return_value.stdout = "".join(self.records)

    def test_partition_and_order(self):
        result = reader.extract(self.root, PAIR[::-1])
        self.assertEqual([row["job"] for row in result["jobs"]], [9410, 9409])
        command = self.command.call_args
        self.assertEqual(command.args[0][:4], ["sacct", "-nXP", "-j", "9410,9409"])
        self.assertEqual(command.kwargs["env"]["TZ"], "UTC")
        for row in result["jobs"]:
            self.assertTrue(all(type(n) in (int, float) for n in row.values()))
            self.assertEqual(row["setup_s"], 54)
            self.assertEqual(row["launcher_s"], 7)
            self.assertEqual(row["rank_s"], 2159)
            self.assertEqual(row["validation_s"], 60)
            self.assertEqual(row["postcheck_s"], 20)
            self.assertAlmostEqual(row["rank_residual_s"], 148.98)
            self.assertAlmostEqual(row["overhead_s"], 289.98)
            self.assertEqual(row["warmup_s"], 210.06)
            self.assertEqual(row["first_update_s"], 82)
            self.assertAlmostEqual(
                row["overhead_s"] + row["all_updates_s"], row["elapsed_s"]
            )

    def test_suite_and_two_host_zip(self):
        for case, jobs, nodes, crop in (
            (
                "suite",
                (("candidate", "candidate-1", 9310), ("baseline", "native-1", 9312)),
                1,
                768,
            ),
            (
                "S01",
                (("baseline", "clean-1", 9392), ("candidate", "clean-1", 9393)),
                2,
                384,
            ),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _, runs, records = fixture(root, jobs, case, nodes, crop)
                self.command.return_value.stdout = records[1]
                (row,) = reader.extract(root, jobs[1:])["jobs"]
                self.assertEqual((row["nodes"], row["crop"]), (nodes, crop))
                observations(root, runs[1], jobs[1], shift=1)
                (observed,) = reader.extract(root, jobs[1:], observe=True)["jobs"]
                data = observed.pop("observation")
                self.assertEqual(observed, row)
                self.assertTrue(all(type(v) in (int, float) for v in data.values()))
                self.assertEqual(data["ranks"], nodes * 8)
                self.assertEqual(data["bounds_per_rank"], 201)
                self.assertAlmostEqual(
                    data["approx_before_updates_s"], 130.01, places=5
                )
                self.assertAlmostEqual(data["approx_after_updates_s"], 18.97, places=5)
                self.assertAlmostEqual(data["max_sample_lag_s"], 0.25)
                self.assertAlmostEqual(
                    data["max_within_node_anchor_skew_s"], 0, places=5
                )
                self.assertAlmostEqual(data["max_within_node_finish_skew_s"], 0.07)
                self.assertAlmostEqual(
                    data["approx_finish_skew_s"], (nodes * 8 - 1) / 100, places=5
                )
                self.assertAlmostEqual(
                    data["approx_finish_to_checkpoint_s"], 9.97, places=5
                )
                self.assertAlmostEqual(data["approx_checkpoint_to_rank_end_s"], 9)

    def test_observer_integrity(self):
        self.command.return_value.stdout = self.records[0]
        folder = observations(self.root, self.runs[0], PAIR[0])
        path = folder / "gpu-00000.json"
        data = json.loads(path.read_bytes())
        stamp = path.stat().st_mtime
        for key, value in (
            ("rank", 1),
            ("job", "9999"),
            ("node", 1),
            ("local", False),
            ("device", "f" * 64),
            ("bounds", data["bounds"][:-1]),
            ("bounds", data["bounds"][:5] + data["bounds"][4:5] + data["bounds"][6:]),
            ("samples", data["samples"][:-1]),
        ):
            write(path, {**data, key: value})
            os.utime(path, (0, stamp))
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.extract(self.root, PAIR[:1], observe=True)
        write(path, data)
        os.utime(path, (0, stamp - 10000))
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR[:1], observe=True)
        os.utime(path, (0, stamp))
        summary = self.runs[0] / "summary.json"
        self.reject_observed(summary, "all_updates_seconds", 2010.01)
        self.reject_observed(summary, "warmup_seconds", 210.05)
        path.unlink()
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR[:1], observe=True)

    def reject_observed(self, path, key, value):
        data = json.loads(path.read_bytes())
        write(path, {**data, key: value})
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR[:1], observe=True)
        write(path, data)

    def test_checkpoint_uses_metadata_only(self):
        run = self.runs[0]
        observations(self.root, run, PAIR[0])
        self.command.return_value.stdout = self.records[0]
        folder = run / "checkpoints"
        path = folder / "last.ckpt"
        epoch = folder / "epoch=1.ckpt"
        with patch.object(Path, "open", side_effect=AssertionError):
            self.assertEqual(reader.checkpoint_mtime(run), epoch.stat().st_mtime)
        os.utime(epoch, (0, 1))
        (record,) = reader.extract(self.root, PAIR[:1], observe=True)["jobs"]
        self.assertNotIn("approx_finish_to_checkpoint_s", record["observation"])
        (folder / "alias.ckpt").symlink_to(epoch.name)
        for bad in ("../else.ckpt", str(epoch), "alias.ckpt", "last.ckpt"):
            path.unlink()
            path.symlink_to(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reader.checkpoint_mtime(run)

    def test_only_verified_roles(self):
        for jobs in (
            [],
            PAIR * 2,
            [("baseline", "candidate-stock", 9409)],
            [("candidate", "candidate-pack", 9409)],
            [("candidate", "../../outside", 9409)],
        ):
            with self.subTest(jobs=jobs), self.assertRaises((ValueError, KeyError)):
                reader.extract(self.root, jobs)
        self.command.assert_not_called()
        self.reject(self.root / "submission/ids", "9410", "9409")
        self.reject(self.root / "submission/ids", "candidate-pack", "new")
        self.reject(self.root / "plan.json", '"off"', '"markers"')
        folder = self.folders[0]
        self.reject(folder / "config", "400", "244")
        self.reject(folder / "id", "9409", "9410")
        self.reject(folder / "run", "9409", "9410")
        self.reject(folder / "audit.json", "1600", "1599")
        self.reject(self.runs[0] / "verified.json", "400", "399")
        (folder / "partial-verified").touch()
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR)

    def reject(self, path, before, after):
        source = path.read_text()
        self.assertIn(before, source)
        path.write_text(source.replace(before, after))
        try:
            with (
                self.subTest(file=path.name, before=before),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, PAIR)
        finally:
            path.write_text(source)

    def test_log_coverage_and_order(self):
        log = self.folders[0] / "job.log"
        for before, after in (
            ("23:58:54Z", "23:58:54"),
            ("23:58:54Z", "23:59:02Z"),
            ("23:58:54Z", "23:57:59Z"),
            ("00:36:00Z", "00:37:00Z"),
            ("private identifiers", "2026-12-25T23:59:00Z"),
            ("Verified compare", "Verified smoke"),
            ("9409", "9410"),
        ):
            self.reject(log, before, after)

    def test_invalid_accounting(self):
        a, b = self.records
        for record in (
            a,
            a + b + b,
            a + b.replace("9410", "9410.0"),
            a + b.replace("9410", "9411"),
            a + b.replace("COMPLETED", "FAILED"),
            a + b.replace("0:0|", "0:1|"),
            a + b.replace("2300", "2299"),
            a + b.replace("2026", "bad"),
            a + a.replace("9409", "9410"),
        ):
            self.command.return_value.stdout = record
            with self.subTest(row=record), self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)

    def test_invalid_summary_and_optional_warmup(self):
        path = self.runs[0] / "summary.json"
        initial = json.loads(path.read_text())
        for key, val in (
            ("finite", 1),
            ("complete", False),
            ("run", "other"),
            ("timed_updates", 200),
            ("updates", 201),
            ("world_size", 16),
            ("crops", 1601),
            ("start_step", 201),
            ("seconds_per_update", 9),
            ("first_update_seconds", 211),
            ("timed_seconds", float("nan")),
            ("all_updates_seconds", 1799),
            ("warmup_seconds", 199),
        ):
            write(path, {**initial, key: val})
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)
        write(path, dict(initial, all_updates_seconds=2200, warmup_seconds=401))
        with self.assertRaises(ValueError):
            reader.extract(self.root, PAIR)
        del initial["warmup_seconds"], initial["first_update_seconds"]
        write(path, initial)
        row = reader.extract(self.root, PAIR)["jobs"][0]
        self.assertNotIn("warmup_s", row)
        self.assertNotIn("first_update_s", row)

    def test_reject_file_and_directory_links(self):
        for path in (
            self.root / "plan.json",
            self.root / "candidate/plan",
            self.folders[0],
            self.runs[0],
            self.folders[0] / "job.log",
        ):
            target = path.with_name("moved")
            path.rename(target)
            path.symlink_to(target)
            with self.assertRaises(ValueError):
                reader.extract(self.root, PAIR)
            path.unlink()
            target.rename(path)

    def test_stdin_sanitized(self):
        # Run the streamed entry point with an in-memory accounting substitute.
        fake = (
            "import subprocess\n"
            "from types import SimpleNamespace\n"
            f"record={self.records[0]!r}\n"
            "subprocess.run=lambda *a,**k: SimpleNamespace(stdout=record)\n"
        )
        observations(self.root, self.runs[0], PAIR[0])
        query = ["candidate", "candidate-stock", "9409"]
        for valid, args in (
            (True, query),
            (True, ["--observe", *query]),
            (True, [*query, "--observe"]),
            (False, query),
        ):
            if not valid:
                (self.folders[0] / "job.log").write_text("private identifiers")
            result = invoke(
                [sys.executable, "-BS", "-", *args],
                cwd=self.root,
                input=fake + Path(reader.__file__).read_text(),
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode == 0, valid)
            self.assertNotIn("private", result.stdout + result.stderr)
            self.assertNotIn(str(self.root), result.stdout + result.stderr)
            if valid:
                row = json.loads(result.stdout)["jobs"][0]
                self.assertEqual(row["job"], 9409)
                self.assertEqual("observation" in row, "--observe" in args)
            else:
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
