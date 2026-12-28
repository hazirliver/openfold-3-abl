"""Verify the synchronous and receive arms with synthetic eight-rank logs."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import receiver_pair as reader
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import example
from scripts.openbind.profiling.test_stack_placement_reader import campaign


def make_arm(root, ref, key, job, seconds, *, loop=False):
    old, archived, old_sensors = ref
    base = root / "candidate"
    folder = shutil.copytree(old, base / f"turbo-768-off.job{job}")
    run = shutil.copytree(archived, base / "runs" / f"compare-turbo-768-{job}")
    if loop:
        path = run / "dispatch.json"
        write(path, reader.read(path) | {rerun.CLIP_CALL: 1})
    (base / "plan" / key).write_text(str(folder))
    (folder / "id").write_text(str(job))
    (folder / "run").write_text(str(run))
    audit = reader.read(folder / "audit.json")
    audit["matches"][0]["run"] = run.name
    write(folder / "audit.json", audit)
    config = run / "runner.yaml"
    old_hash = rerun.sha(config)
    config.write_text(config.read_text().replace(str(archived), str(run)))
    hashes = run / "inputs.sha256"
    hashes.write_text(
        hashes.read_text()
        .replace(str(archived), str(run))
        .replace(old_hash, rerun.sha(config))
    )
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    receive = key == "candidate-receive"
    for rank in range(8):
        device = f"{95000 + rank:064x}"
        metrics = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        rows[0]["device_assignment"] = device
        for row in rows[1:-2]:
            row["seconds"] = seconds
            if receive and rank == 1 and row["step"] == 230:
                (draw,) = row["microbatches"]
                draw["components"]["loss"] = row["loss"] = 2.0
                draw["grad_norm"] = row["grad_norm"] = 20.0
        rows[-2]["timed_seconds"] = 180 * seconds
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        file = f"gpu-{rank:05d}.json"
        sensor = reader.read(old_sensors / file)
        sensor.update(
            job=str(job),
            device=device,
            bounds=[[200 + i, 2 + seconds * i] for i in range(201)],
            samples=sensor["samples"][: seconds * 100 + 2],
        )
        write(obs / file, sensor)
        resource_dir = folder / f"rank-{rank}"
        resource_dir.mkdir()
        snapshots = [
            dict(
                step=step,
                fds=100 + rank,
                fd_limit=1024,
                shared_free=2**32,
                shared_total=2**33,
                peak_kib=2**23,
            )
            for step in (201, 220, 400)
        ]
        write(resource_dir / "resource-check.json", snapshots)
        if receive:
            write(
                resource_dir / "receiver.json",
                dict(rank=rank, resources=snapshots, deliveries=example(200)),
            )
    write(run / "summary.json", compare_runs.load_run(run)[0])
    return folder, run, obs


class ReceiverPairTests(unittest.TestCase):
    loop = False

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = Path(tmp.name).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private dataset")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        archive = (stage / rerun.PHASE_PROBE_REFERENCE).parents[2]
        cls.ref = campaign(archive, 9310, 5)
        root = cls.root = stage / "profiling/private"
        root.mkdir()
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            candidate_name="stack-compile",
            turbo_runtime=8399,
            shared_prefetch=8,
            experiment="stack-compile",
            receiver_pair=True,
            receiver_loop=cls.loop,
        )
        rerun.receiver_pair_plan(plan)
        write(root / "plan.json", plan)
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "candidate candidate-sync 9500\ncandidate candidate-receive 9501\n"
        )
        cls.sync = make_arm(root, cls.ref, "candidate-sync", 9500, 5, loop=cls.loop)
        cls.receive = make_arm(
            root, cls.ref, "candidate-receive", 9501, 4, loop=cls.loop
        )

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "9500", "9501"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(reader.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_clean_receipts(self):
        result = self.stdin()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "sha256", str(self.root), "example", "a" * 64):
            self.assertNotIn(marker, result.stdout)
        report = json.loads(result.stdout)
        if self.loop:
            self.assertIs(report["receiver_loop"], True)
        else:
            self.assertNotIn("receiver_loop", report)
        a, b, comparison = report["sync"], report["receive"], report["comparison"]
        self.assertEqual([a["job"], b["job"]], [9500, 9501])
        self.assertEqual(report["reference_job"], 9310)
        self.assertEqual(comparison["speedup"], 1.25)
        self.assertEqual(comparison["p95_saved_s"], 1)
        self.assertEqual(comparison["all_updates_saved_s"], 200)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["worst_step"], 230)
        self.assertEqual(comparison["max_abs_mean_loss_delta"], 1 / 8)
        self.assertEqual(comparison["worst_step_largest_rank_delta"], 1)
        self.assertEqual(b["preclip"]["above_threshold"], 1)
        self.assertAlmostEqual(comparison["mean_capped_norm_delta"], 9 / 1600)
        self.assertEqual(b["valid_tokens_per_second"], 602)
        self.assertEqual(b["peak_allocated_bytes"], 123)
        self.assertEqual(b["telemetry"]["joules"], 630 * 720 * 8)
        self.assertEqual(b["power"]["full_near_limit"], 90 * 8)
        self.assertEqual(b["power"]["intervals_near"], 359 * 8)
        self.assertNotIn("receiver", a)
        self.assertEqual(a["resources"], b["resources"])
        self.assertEqual(a["resources"]["max_open_fds"], 107)
        self.assertEqual(b["receiver"]["warmup"]["deliveries"], 160)
        self.assertEqual(b["receiver"]["timed"]["deliveries"], 1440)
        self.assertEqual(b["receiver"]["timed"]["ready"], 720)

    def test_only_receive_has_200_step_evidence(self):
        source = self.receive[0] / "rank-0/receiver.json"
        dest = self.sync[0] / "rank-0/receiver.json"
        shutil.copyfile(source, dest)
        try:
            with self.assertRaises(ValueError):
                reader.resources(self.sync[0], False)
        finally:
            dest.unlink()
        for path, before, after in (
            (source, '"batches": 200', '"batches": 44'),
            (source, '"ordinal": 200', '"ordinal": 199'),
            (source, '"cpu_unpinned": 4', '"cpu_unpinned": 0'),
            (source, '"fds": 100', '"fds": 99'),
            (source.with_name("resource-check.json"), '"step": 400', '"step": 244'),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                reader.resources(self.receive[0], True)

    def test_submission_and_redaction(self):
        for jobs in ((9501, 9500), (9500, 9500), (9310, 9501)):
            with self.assertRaises(ValueError):
                reader.extract(self.root, *jobs)
        helper = self.root / "candidate/src/scripts/openbind/profiling/receive_rank.py"
        with replaced(helper, "import os", "import private"):
            result = self.stdin()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Receiver verification failed", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
        self.assertNotIn("private", result.stderr)

    def test_mismatched_board_even_with_consistent_sensor(self):
        _, run, obs = self.receive
        summary = run / "summary.json"
        before = f"{95001:064x}"
        after = "c" * 64
        with (
            replaced(run / "metrics/rank-00001.jsonl", before, after),
            replaced(obs / "gpu-00001.json", before, after),
            replaced(
                summary,
                reader.read(summary)["provenance"]["placement"],
                compare_runs.load_run(run)[0]["provenance"]["placement"],
            ),
            self.assertRaisesRegex(ValueError, "same ordered H100"),
        ):
            reader.extract(self.root, 9500, 9501)

    def test_reference_and_schedule(self):
        for path, before, after in (
            (self.ref[1] / "chunk-00001.json", '"height": 3991', '"height": 3992'),
            (self.receive[1] / "dispatch.json", ": 492", ": 491"),
            (self.sync[1] / "inputs.sha256", "8051", "8052"),
            (self.sync[0] / "audit.json", "audit-8050", "audit-8051"),
            (self.receive[2] / "gpu-00006.json", "[230, 122]", "[230, 123]"),
            (self.receive[0] / "node", "private", "different"),
        ):
            with (
                self.subTest(path=path),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, 9500, 9501)

    def test_clip_dispatch_cannot_be_hidden_by_normalization(self):
        for arm in (self.ref, self.sync, self.receive):
            path = arm[1] / "dispatch.json"
            bad = reader.read(path)
            if self.loop and arm is not self.ref:
                self.assertEqual(bad.pop(rerun.CLIP_CALL), 1)
            else:
                bad[rerun.CLIP_CALL] = 1
            with (
                self.subTest(run=arm[1].name),
                replaced(path, path.read_text(), json.dumps(bad)),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, 9500, 9501)


class ReceiverLoopTests(ReceiverPairTests):
    loop = True
