"""Offline checks for process coordination, rank waits and private receipts."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.openbind.profiling import tpf_concurrent_gate as gate
from scripts.openbind.profiling.test_tpf_concurrent_build import ENV, example

JOB = 10011
MASK = set(range(64))
SELECTED = set(range(0, 64, 4))

# The concurrent builder *cannot* complete until ranks have actually started.
# The ranks *cannot* complete until the coordinator has verified the builder.
# A short deadline also bounds these children if a coordinator assertion fails.
CHILD = """
import os, sys, time
from pathlib import Path

role, mode, fault = sys.argv[1:]
attempt = Path(os.environ["ATTEMPT"])
ready = Path(os.environ["OF3_TPF_JOINT"] + ".ready")

def wait(path):
    end = time.monotonic() + 5
    while not path.exists():
        if time.monotonic() > end:
            sys.exit(90)
        time.sleep(0.005)

if role == "builder":
    if mode == "concurrent":
        wait(attempt / "started")
    if fault == "builder":
        sys.exit(31)
    if fault in ("early", "blocked"):
        wait(attempt / "never")
    for name in ("concurrent-build", "joint-build"):
        (attempt / (name + ".json")).write_text('{"value":42}')
else:
    assert ready.exists() == (mode == "serial")
    (attempt / "started").touch()
    if fault == "verify":
        wait(attempt / "during-check")
        sys.exit(0)
    if fault == "early":
        sys.exit(0)
    wait(ready)
    if fault == "ranks":
        sys.exit(32)
"""


class Scratch(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.base = root / "candidate"
        self.attempt = self.base / "candidate-smoke.local"
        self.attempt.mkdir(parents=True)
        self.target = root / "joint.local"
        self.target.mkdir(mode=0o700)
        self.enterContext(
            patch.dict(
                os.environ,
                dict(
                    ENV,
                    TMPDIR=str(root),
                    OF3_TPF_JOINT=str(self.target),
                    ATTEMPT=str(self.attempt),
                    PAIR_ROOT=str(root),
                    RUN_KEY="candidate-smoke",
                    OF3_COORDINATOR_START_NS=str(gate.time_ns()),
                    STOP="205",
                    SLURM_JOB_ID=str(JOB),
                    SLURM_LOCALID="2",
                ),
            )
        )
        self.ready = gate._signal("ready")
        self.failed = gate._signal("failed")
        self.receipt = self.attempt / "startup.json"


class Coordinator(Scratch):
    def setUp(self):
        super().setUp()
        self.processes = []
        self.addCleanup(self.reap)
        self.enterContext(patch.object(gate, "POLL", 0.005))
        self.enterContext(patch.object(gate.os, "sched_getaffinity", return_value=MASK))
        self.enterContext(
            patch.object(gate.build, "select", return_value=(SELECTED, 32))
        )
        self.check = self.enterContext(patch.object(gate.build, "validate"))
        self.verify = self.enterContext(
            patch.object(gate.dual, "_verify", return_value={"value": 42})
        )

    def reap(self):
        for proc in self.processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)

    def coordinate(self, mode, fault=""):
        # Substitute both executable paths before any subprocess is started.
        popen = subprocess.Popen
        command = ["offline-ranks"]

        def spawn(cmd, **kwargs):
            if cmd == command:
                self.assertNotIn("env", kwargs)
                role = "ranks"
            else:
                self.assertEqual(cmd, [sys.executable, "-B", "-m", gate.MODULE])
                self.assertIs(kwargs["start_new_session"], True)
                self.assertEqual(
                    kwargs["env"]["PATH"], "/usr/local/cuda/bin:" + os.environ["PATH"]
                )
                role = "builder"
            proc = popen(
                [sys.executable, "-IBS", "-c", CHILD, role, mode, fault], **kwargs
            )
            self.processes.append(proc)
            return proc

        with patch.object(gate.subprocess, "Popen", side_effect=spawn):
            gate.coordinate(mode, command, JOB, self.attempt)

    def success(self, mode):
        path = os.environ["PATH"]
        self.coordinate(mode)
        self.assertEqual([p.returncode for p in self.processes], [0, 0])
        self.assertEqual(os.environ["PATH"], path)
        self.assertTrue(self.ready.is_file())
        self.assertFalse(self.failed.exists())
        self.check.assert_called_once_with(
            {"value": 42}, gate.rerun.TPF_JOINT_TEXT, JOB
        )
        self.verify.assert_called_once_with(self.target, gate.rerun.TPF_JOINT_TEXT)
        log = gate.build._read(self.receipt)
        self.assertEqual((log["mode"], log["job"]), (mode, JOB))
        self.assertEqual(log["mask"], sorted(MASK))
        self.assertGreater(log["wrapper_ns"], 0)
        self.assertEqual(log["selected"], sorted(SELECTED))
        middle = ["ready", "srun"] if mode == "serial" else ["srun", "ready"]
        times = [log[k] for k in ("launch", *middle, "exit")]
        self.assertEqual(times, sorted(set(times)))

    def test_serial(self):
        self.success("serial")

    def test_concurrent(self):
        self.success("concurrent")

    def failure(self, mode, fault, results, ready=False):
        with self.assertRaises(ValueError):
            self.coordinate(mode, fault)
        self.assertTrue(self.failed.is_file())
        self.assertEqual(self.ready.exists(), ready)
        self.assertFalse(self.receipt.exists())
        self.assertEqual([p.returncode for p in self.processes], results)

    def test_serial_builder_failure_skips_ranks(self):
        self.failure("serial", "builder", [31])
        self.verify.assert_not_called()

    def test_concurrent_builder_failure_reaps_ranks(self):
        self.failure("concurrent", "builder", [31, -signal.SIGTERM])
        self.check.assert_not_called()

    def test_early_rank_exit_kills_builder_group_even_on_zero(self):
        with patch.object(gate.os, "killpg", wraps=os.killpg) as kill:
            self.failure("concurrent", "early", [-signal.SIGKILL, 0])
            kill.assert_called_once_with(self.processes[0].pid, signal.SIGKILL)
        self.check.assert_not_called()

    def test_ranks_exit_during_verification(self):
        def verify(*args):
            (self.attempt / "during-check").touch()
            self.assertEqual(self.processes[-1].wait(timeout=5), 0)
            return {"value": 42}

        self.verify.side_effect = verify
        self.failure("concurrent", "verify", [0, 0])

    def test_rejected_private_receipt_keeps_gate_closed(self):
        self.verify.return_value = {"value": 41}
        self.failure("concurrent", "", [0, -signal.SIGTERM])

    def test_rejected_clock_keeps_gate_closed(self):
        self.check.side_effect = ValueError("clock")
        self.failure("serial", "", [0])
        self.verify.assert_not_called()

    def test_rank_failure_after_publication(self):
        self.failure("concurrent", "ranks", [0, 32], ready=True)

    def test_deadline(self):
        with patch.object(gate, "BUILD_LIMIT", 0):
            self.failure("concurrent", "blocked", [-signal.SIGKILL, -signal.SIGTERM])

    def test_timeout_escalation(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("offline", 30), 0]
        gate._stop(proc)
        self.assertEqual(
            proc.mock_calls,
            [
                call.poll(),
                call.terminate(),
                call.wait(timeout=30),
                call.kill(),
                call.wait(timeout=5),
            ],
        )

    def test_stale_attempt_and_mode(self):
        with self.assertRaises(ValueError):
            self.coordinate("unsupported")
        for path in (self.ready, self.failed, self.receipt):
            path.symlink_to(self.attempt / "missing")
            try:
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    self.coordinate("serial")
            finally:
                path.unlink()
        self.assertEqual(self.processes, [])


class Rank(Scratch):
    def setUp(self):
        super().setUp()
        self.events = []
        self.trainer = SimpleNamespace(
            global_step=200,
            global_rank=2,
            world_size=8,
            strategy=SimpleNamespace(barrier=lambda: self.events.append("barrier")),
        )
        self.threads = set(range(16, 24))
        self.enterContext(
            patch.object(gate.os, "sched_getaffinity", return_value=self.threads)
        )
        gate.build._write(self.attempt / "joint-build.json", {"value": 42})

        def verify(folder, pins):
            self.assertEqual(folder, self.target)
            self.assertEqual(pins, gate.rerun.TPF_JOINT_TEXT)
            self.events.append("verify")
            return {"value": 42}

        self.enterContext(patch.object(gate.dual, "_verify", side_effect=verify))

    def wait(self):
        return gate.wait(self.trainer, 2, 1, self.threads)

    def test_wait_before_verified_barrier(self):
        def signal_ready(seconds):
            self.assertEqual(seconds, gate.POLL)
            self.events.append("poll")
            self.ready.touch()

        with (
            patch.object(gate, "sleep", signal_ready),
            patch.object(gate, "monotonic_ns", side_effect=[2, 3, 4, 5, 6]),
        ):
            result = self.wait()
        self.assertEqual(self.events, ["poll", "verify", "barrier"])
        self.assertEqual(
            result,
            dict(
                job=JOB,
                rank=2,
                threads=sorted(self.threads),
                entry=1,
                arrival=2,
                observed=4,
                verified=5,
                release=6,
            ),
        )

    def test_deadline_failure_and_unsafe_ready(self):
        with patch.object(gate, "BUILD_LIMIT", 0), self.assertRaises(ValueError):
            self.wait()
        self.failed.touch()
        with self.assertRaises(ValueError):
            self.wait()
        self.ready.touch()
        with self.assertRaises(ValueError):
            self.wait()
        self.failed.unlink()
        self.ready.unlink()
        self.ready.symlink_to(self.attempt / "joint-build.json")
        with self.assertRaises(ValueError):
            self.wait()
        self.assertFalse(self.events)

    def test_rank_guards(self):
        self.ready.touch()
        for field, value in (
            ("global_step", 201),
            ("global_rank", 1),
            ("world_size", 7),
        ):
            with (
                patch.object(self.trainer, field, value),
                self.assertRaises(ValueError),
            ):
                self.wait()
        with self.assertRaises(ValueError):
            gate.wait(self.trainer, 2, 1, set(range(8)))
        with patch.dict(os.environ, SLURM_LOCALID="1"), self.assertRaises(ValueError):
            self.wait()
        self.assertFalse(self.events)

    def test_bad_receipt_never_enters_barrier(self):
        (self.attempt / "joint-build.json").write_text("{}")
        self.ready.touch()
        with self.assertRaises(ValueError):
            self.wait()
        self.assertEqual(self.events, ["verify"])


class Arguments(Scratch):
    def test_exact_rank_invocation(self):
        config = self.base / "runs" / f"compare-turbo-768-{JOB}" / "runner.yaml"
        command = [*gate.ARGS, gate.BODY, "ob0", str(config)]
        gate.build._write(self.base.parent / "plan.json", {})
        with (
            patch.object(Path, "cwd", return_value=self.base / "src"),
            patch.object(gate.rerun, "TPF_JOINT_FILES", [Path(gate.__file__).name]),
            patch.object(gate.rerun, "validate_tpf_joint") as validate,
            patch.object(gate, "coordinate") as coordinate,
            patch.object(sys, "argv", ["gate", "serial", *command]),
        ):
            gate.main()
            coordinate.assert_called_once_with("serial", command, JOB, self.attempt)
            validate.assert_called_once_with({})
            coordinate.reset_mock()
            for option, bad in (
                ("-n8", "-n7"),
                ("-c8", "-c16"),
                ("--gpu-bind=none", "--gpu-bind=single"),
                (gate.BODY, gate.BODY + " "),
                (str(config), "runner.yaml"),
            ):
                argv = [bad if arg == option else arg for arg in sys.argv]
                with patch.object(sys, "argv", argv), self.assertRaises(ValueError):
                    gate.main()
            for key, value in (
                ("SLURM_JOB_ID", "10010"),
                ("STOP", "400"),
                ("RUN_KEY", "candidate-other"),
                ("ATTEMPT", str(self.base)),
                ("SLURM_CPUS_PER_TASK", "16"),
            ):
                with (
                    patch.dict(os.environ, {key: value}),
                    self.assertRaises(ValueError),
                ):
                    gate.main()
            coordinate.assert_not_called()

    def test_private_parent(self):
        with (
            patch.dict(os.environ, OF3_TPF_JOINT=str(self.attempt / "joint.tmp")),
            self.assertRaises(ValueError),
        ):
            gate._signal("ready")


class Export(Scratch):
    def setUp(self):
        super().setUp()
        builder, pins = example()
        self.enterContext(patch.object(gate.rerun, "TPF_JOINT_TEXT", pins))
        self.origin = builder["start_ns"] - 100
        ready = builder["published_ns"] + 100
        gate.build._write(self.attempt / "concurrent-build.json", builder)
        gate.build._write(
            self.receipt,
            dict(
                mode="concurrent",
                job=JOB,
                mask=sorted(MASK),
                selected=sorted(SELECTED),
                wrapper_ns=150_000_000,
                launch=self.origin,
                srun=self.origin + 1,
                ready=ready,
                exit=ready + 1000,
            ),
        )
        for i in range(8):
            rank = self.attempt / f"rank-{i}"
            rank.mkdir()
            gate.build._write(
                rank / "startup.json",
                dict(
                    rank=i,
                    job=JOB,
                    threads=list(range(i * 8, i * 8 + 8)),
                    entry=self.origin + 2,
                    arrival=ready - 50,
                    observed=ready + 1,
                    verified=ready + 2,
                    release=ready + 3,
                    install=ready + 4,
                    installed=ready + 5,
                ),
            )

    def test_remove_clock_origin_and_cpu_ids(self):
        data = gate.export(self.attempt, JOB)
        master, builder, ranks = data["master"], data["builder"], data["ranks"]
        self.assertEqual(
            master.keys(), {*gate.MASTER_CLOCKS, "mode", "job", "wrapper_ns"}
        )
        self.assertEqual((master["launch"], master["srun"]), (0, 1))
        self.assertEqual(builder["start_ns"], 100)
        self.assertEqual(len(ranks), 8)
        for row in ranks:
            self.assertEqual(row.keys(), {*gate.RANK_CLOCKS, "shared_threads"})
            self.assertEqual((row["entry"], row["shared_threads"]), (2, 2))
            self.assertEqual(row["observed"], master["ready"] + 1)
        self.assertNotIn(str(self.origin), json.dumps(data))

    def test_reject_mask_or_clock_corruption(self):
        first = self.attempt / "rank-0/startup.json"
        for file, field, value in (
            (self.receipt, "job", JOB + 1),
            (self.receipt, "mode", "unknown"),
            (self.receipt, "mask", [False, *range(1, 64)]),
            (self.receipt, "selected", [False, *range(4, 64, 4)]),
            (self.receipt, "selected", list(range(15)) + [64]),
            (self.receipt, "mask", [0] * 64),
            (first, "threads", list(range(8, 16))),
            (first, "threads", [0] * 8),
            (first, "threads", [False, *range(1, 8)]),
            (first, "threads", list(range(7)) + [64]),
            (first, "rank", 1),
            (first, "job", JOB + 1),
            (first, "release", self.origin - 1),
            (first, "arrival", True),
            (first, "secret", "hidden"),
        ):
            previous = file.read_text()
            file.write_text(json.dumps(json.loads(previous) | {field: value}))
            try:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    gate.export(self.attempt, JOB)
            finally:
                file.write_text(previous)
