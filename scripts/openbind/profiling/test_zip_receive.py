"""Exercise the staged 384-token postcheck and the anonymous stdin reader."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_compare, zip_receive
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_queue_thread import example
from scripts.openbind.profiling.test_zip_compare import telemetry
from scripts.openbind.profiling.test_zip_results import counters


def arm(root, key, job, seconds):
    base = root / "candidate"
    attempt, run = fixture(base, key, str(job), 12)
    (attempt / "node").write_text("private")
    proof = zip_compare.proof(base / "src", "zip-wide-12")
    counters(attempt, "candidate", proof)
    audit = zip_receive.graph.read(attempt / "audit.json")
    audit["audit"] = "audit-8047"
    write(attempt / "audit.json", audit)
    stage = root.parents[1]
    parent = stage / "runs/parent-cueq-384-8051/checkpoints/last.ckpt"
    config = run / "runner.yaml"
    config.write_text(
        config.read_text() + "  batch_size: 1\n  epoch_len: 1600\n"
        f"  restart_checkpoint_path: {parent}\n  devices: 8\n  num_nodes: 1\n"
    )
    hooks = [
        f"scripts/openbind/{k}.py"
        for k in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    ]
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(config)}  {config}\n{'a' * 64}  {parent}\n"
        f"{rerun.sha(stage / 'pilot.sha256')}  {stage}/pilot.sha256\n"
        + "".join(f"{rerun.sha(base / 'src' / name)}  {name}\n" for name in hooks)
    )
    for rank in range(8):
        directory = attempt / f"rank-{rank}"
        directory.mkdir()
        resources = [
            dict(
                step=step,
                fds=120 + rank,
                fd_limit=2048,
                shared_free=2**32,
                shared_total=2**33,
                peak_kib=2**23,
            )
            for step in (201, 220, 400)
        ]
        write(directory / "resource-check.json", resources)
        if key == "clean-2":
            write(
                directory / "receiver.json",
                dict(
                    rank=rank,
                    resources=resources,
                    deliveries=dict(example(200), prefetch=12),
                ),
            )
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows[1:-2]:
            row.update(seconds=seconds, peak_reserved_bytes=512)
            if row["step"] == 227 and rank == 2 and key == "clean-2":
                (m,) = row["microbatches"]
                m["grad_norm"] = row["grad_norm"] = 15.0
                m["components"]["loss"] = row["loss"] = 2.0
        rows[-2]["timed_seconds"] = 180 * seconds
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(run / "summary.json", compare_runs.load_run(run)[0])
    obs = root / "observations" / f"candidate-{key}"
    telemetry(obs, job, run)
    return attempt, run, obs


class ZipReceiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        root = cls.root = stage / "profiling/private"
        root.mkdir(parents=True)
        plan = cls.plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            zip_wide_12=True,
            zip_receiver_pair=True,
            turbo_runtime=8399,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "candidate clean-1 95001\ncandidate clean-2 95002\n"
        )
        cls.sync = arm(root, "clean-1", 95001, 5)
        cls.receive = arm(root, "clean-2", 95002, 4)

    def execute(self, key=None):
        if key is not None:
            folder, run, _ = self.sync if key == "clean-1" else self.receive
            args = [
                "-m",
                "scripts.openbind.profiling.zip_receive",
                str(run),
                str(folder),
                key,
            ]
            source = None
        else:
            args = ["-", "95001", "95002"]
            source = Path(zip_receive.__file__).read_text()
        return subprocess.run(
            [sys.executable, "-B", "-S", *args],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=source,
            text=True,
            capture_output=True,
        )

    def reject(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("ZIP receiver verification failed", result.stderr)
        self.assertNotIn("private", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)

    def test_plan_is_an_exact_extension(self):
        original = json.dumps(self.plan)
        self.assertEqual(zip_receive.validate_plan(self.plan).depth, 12)
        self.assertEqual(json.dumps(self.plan), original)
        with self.assertRaises(ValueError):
            zip_compare.validate_plan(self.plan)
        for change in (
            dict(receiver_pair_384=1),
            dict(receiver_sha256="a" * 64),
            dict(depth=8),
            dict(experiment="zip-stream"),
            dict(jobs=zip_receive.graph.JOBS),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(train_seed=43),
            dict(backend="native"),
            dict(shared_graph_loop=False),
            dict(observe=0),
            dict(candidate_head="0" * 40),
            dict(zip_parity_sha256="0" * 64),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_receive.validate_plan(self.plan | change)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                "import zip_receive, json, sys\n"
                "zip_receive.validate_plan(json.load(sys.stdin))",
            ],
            cwd=rerun.HERE,
            input=original,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_before_verified_and_reader_afterward(self):
        for key, (folder, _, _) in zip(
            zip_receive.KEYS, (self.sync, self.receive), strict=True
        ):
            marker = folder / "verified"
            marker.unlink()
            try:
                worker = self.execute(key)
                self.assertEqual(worker.returncode, 0, worker.stderr)
                self.assertEqual(worker.stdout, "")
                self.assertFalse(marker.exists())
                self.reject(self.execute())
            finally:
                marker.touch()

    def test_only_handoff_changes(self):
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "example", "sha256", "rank-00000", str(self.root)):
            self.assertNotIn(marker, result.stdout)
        out = json.loads(result.stdout)
        sync, receive, gain = out["sync"], out["receive"], out["comparison"]
        self.assertEqual(out["cpu_job"], 9330)
        self.assertEqual(
            out["candidate_traffic_per_run"]["221_400"]["native_members"], 14093
        )
        self.assertEqual(
            out["candidate_traffic_per_run"]["201_400"]["fallback_members"], 0
        )
        self.assertEqual([sync["job"], receive["job"]], [95001, 95002])
        self.assertNotIn("receiver", sync)
        self.assertEqual(receive["receiver"]["timed"]["deliveries"], 1440)
        self.assertEqual(sync["archive_elapsed_s"], receive["archive_elapsed_s"])
        self.assertEqual(sync["worker_peak_kib"], 1031)
        self.assertEqual(receive["resources"]["max_open_fds"], 127)
        self.assertEqual(receive["valid_tokens_per_second"], 602)
        self.assertEqual(receive["power"]["full_and_90pct"], 1440)
        self.assertEqual(receive["power"]["intervals_90pct"], 1432)
        self.assertEqual(receive["telemetry"]["j_update"], 640 * 8 * 4)
        self.assertEqual(receive["preclip"]["above_threshold"], 1)
        self.assertEqual(gain["worst_step"], 227)
        self.assertEqual(gain["p95_saved_s"], 1)
        self.assertEqual(gain["all_updates_saved_s"], 200)
        self.assertEqual(gain["throughput_pct"], 25)

    def test_reject_wrong_traffic_resources_and_clocks(self):
        for path, before, after, key in (
            (
                self.receive[0] / "rank-1/receiver.json",
                '"prefetch": 12',
                '"prefetch": 8',
                "clean-2",
            ),
            (
                self.receive[0] / "rank-1/receiver.json",
                '"fds": 121',
                '"fds": 123',
                "clean-2",
            ),
            (
                self.sync[0] / "zip-rss/candidate-2.json",
                '"count": 200',
                '"count": 44',
                "clean-1",
            ),
            (
                self.sync[0] / "zip-stream/candidate-0-200.json",
                '"native_members": 1936',
                '"native_members": 1937',
                "clean-1",
            ),
            (self.sync[2] / "gpu-00003.json", "[221, 107]", "[221, 108]", "clean-1"),
            (self.receive[0] / "audit.json", "audit-8047", "audit-8050", "clean-2"),
            (self.receive[1] / "dispatch.json", ": 376", ": 375", "clean-2"),
            (self.root / "submission/ids", "clean-2", "clean-1", None),
            (self.receive[0] / "node", "private", "other", None),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                self.reject(self.execute(key))

    def test_per_rank_volume_at_same_totals(self):
        folder = self.receive[0] / "zip-stream"
        with (
            replaced(
                folder / "candidate-0-200.json",
                '"native_members": 1936',
                '"native_members": 1935',
            ),
            replaced(
                folder / "candidate-1-200.json",
                '"native_members": 1936',
                '"native_members": 1937',
            ),
        ):
            self.assertEqual(self.execute("clean-2").returncode, 0)
            self.reject(self.execute())

    def test_reject_changed_device_with_consistent_sensors(self):
        _, run, obs = self.receive
        summary = run / "summary.json"
        old = zip_receive.graph.read(summary)["provenance"]["placement"]
        with (
            replaced(run / "metrics/rank-00001.jsonl", f"{1:064x}", "c" * 64),
            replaced(obs / "gpu-00001.json", f"{1:064x}", "c" * 64),
            replaced(
                summary, old, compare_runs.load_run(run)[0]["provenance"]["placement"]
            ),
        ):
            self.assertEqual(self.execute("clean-2").returncode, 0)
            self.reject(self.execute())
