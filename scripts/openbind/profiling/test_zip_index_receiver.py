"""Offline rehearsal of the two background-receiver index jobs."""

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_compare, zip_index
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_index import arm


def exercise_rank():
    """Run the actual staged wrapper with a synthetic pilot and IPC boundary."""
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.openbind.profiling import zip_index_receiver_rank as entry
    from scripts.openbind.profiling import zip_worker

    class Counts:
        def on_train_start(self, trainer, module):
            self.expected = []

        def _instrument(self, obj, name, key):
            assert obj is source and name == "_split_ordered_groups"

    path = Path(sys.argv[1])
    attempt, side, rank = zip_worker._config(path)
    assert side == Path(os.environ["C"]).name and rank == 0
    dispatch = SimpleNamespace(DispatchCounts=Counts)
    source = SimpleNamespace()
    if side == "candidate":
        source._split_ordered_groups = object()
    metrics = object()
    routed = []

    def main(target):
        assert target == path and zip_worker._config(path) == (attempt, "candidate", 0)
        counts = dispatch.DispatchCounts()
        counts.on_train_start(SimpleNamespace(is_global_zero=True), None)
        expected = [entry.zip_index.CALL] if side == "candidate" else []
        assert counts.expected == expected
        routed.append("pilot")

    def receive(target, rank, role, directory, observed, pilot, queue):
        assert role == "candidate-receive" and rank == 0
        assert directory == attempt / "rank-0" and observed is metrics
        assert queue is entry.queue_thread
        routed.append("receiver")
        pilot.main(target)

    with (
        patch.object(entry.zip_index_rank, "import_module", return_value=source),
        patch.object(entry.receive_rank, "run", receive),
    ):
        entry.run(path, SimpleNamespace(main=main), dispatch, zip_worker, metrics)
    assert routed == ["receiver", "pilot"]
    assert dispatch.DispatchCounts is Counts
    assert zip_worker._config(path) == (attempt, side, rank)


class IndexReceiverTests(unittest.TestCase):
    index_first = False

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
            turbo_runtime=8399,
            zip_wide_12=True,
            zip_index_pair=True,
            zip_index_receiver=True,
            index_first=cls.index_first,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        cls.dry = stage / "trial"
        shutil.copytree(root, cls.dry, copy_function=os.link)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=cls.dry, check=True, capture_output=True
        )
        (root / "submission").mkdir()
        cls.order = zip_index.SIDES[::-1] if cls.index_first else zip_index.SIDES
        cls.jobs = dict(zip(cls.order, (95001, 95002), strict=True))
        cls.ledger = root / "submission/ids"
        cls.ledger.write_text(
            "".join(f"{side} clean-1 {job}\n" for side, job in cls.jobs.items())
        )
        cls.arms = {}
        for i, side in enumerate(zip_index.SIDES):
            attempt, run, _ = arm(root, side, cls.jobs[side], 5 - i)
            cls.arms[side] = attempt, run
            for rank in range(8):
                folder = attempt / f"rank-{rank}"
                folder.mkdir()
                row = record(rank, 200)
                row["deliveries"]["prefetch"] = 12
                write(folder / "receiver.json", row)
                write(folder / "resource-check.json", row["resources"])

    def test_cli_and_exact_plan(self):
        cli = [
            sys.executable,
            "-B",
            "-S",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--zip-wide-12",
            "--zip-index-receiver",
        ]
        if self.index_first:
            cli.extend(["--index-first", "--node", "worker-2"])
        result = subprocess.run(
            [*cli, "--zip-index-pair"], capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(zip_index.validate_plan(plan, receiver=True).depth, 12)
        self.assertEqual(plan["jobs"], [[s, "clean-1", "off"] for s in self.order])
        self.assertIs(plan.get("index_first"), True if self.index_first else None)
        self.assertEqual(plan["receiver_sha256"], rerun.ZIP_RECEIVER_SHA256)
        self.assertEqual(plan["patch_sha256"], zip_index.PATCH)
        for verifier in (zip_compare.validate_plan, zip_index.validate_plan):
            with self.assertRaises(ValueError):
                verifier(plan)
        for change in (
            dict(index_receiver_384=1),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(index_receiver_rank_sha256=rerun.ZIP_INDEX_RANK_SHA256),
            dict(receiver_pair_384=True),
            dict(receiver_first=True),
            dict(jobs=plan["jobs"][::-1]),
            dict(index_first=False),
            dict(index_first=1),
            dict(index_first="true"),
            dict(per_node=4),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_index.validate_plan(plan | change, receiver=True)
        for flags in (
            [],
            ["--zip-receiver-pair"],
            ["--zip-index-pair", "--pairs", "3"],
            ["--zip-index-pair", "--node", "a,b"],
            ["--zip-index-pair", "--zip-gc-observe"],
            ["--zip-index-pair", "--turbo-smoke"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    subprocess.run([*cli, *flags], capture_output=True).returncode, 2
                )

    def test_dry_sequence_and_helpers(self):
        cmds = (self.dry / "submission/commands").read_text().splitlines()
        self.assertEqual(len(cmds), 2)
        self.assertNotIn("--dependency", cmds[0])
        self.assertIn("--dependency=afterok:100", cmds[1])
        self.assertIn("--kill-on-invalid-dep=yes", cmds[1])
        self.assertEqual(
            (self.dry / "submission/ids").read_text().splitlines(),
            [f"{s} clean-1 {100 + i}" for i, s in enumerate(self.order)],
        )
        for i, (side, cmd) in enumerate(zip(self.order, cmds, strict=True)):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
            self.assertIn("-t 00:45:00", cmd)
            folder = compare_runs.attempt(self.dry, side, "clean-1")
            self.assertEqual((folder / "id").read_text().strip(), str(100 + i))
            job = (folder / "job").read_text()
            entry = "exec python scripts/openbind/profiling/zip_index_receiver_rank.py"
            self.assertEqual(job.count(entry), 1)
            check = "python -m scripts.openbind.profiling.zip_index "
            self.assertLess(job.index("check_audit.py"), job.index(check))
            self.assertLess(job.index(check), job.index('touch "$ATTEMPT/verified"'))
            tools = self.root / side / "src/scripts/openbind/profiling"
            zip_index.check_receiver(tools, self.plan)
            self.assertFalse((tools / "zip_receive_rank.py").exists())
            with (
                replaced(tools / "queue_thread.py", "== 12", "== 8"),
                self.assertRaises(ValueError),
            ):
                zip_index.stage(self.root, self.plan)

    def test_both_staged_entry_points(self):
        for side, (attempt, run) in self.arms.items():
            env = dict(
                PYTHONPATH=f"{side}/src",
                PAIR_ROOT=str(self.root),
                C=str(attempt.parent),
                ATTEMPT=str(attempt),
                RUN_KEY="clean-1",
                SLURM_JOB_ID=(attempt / "id").read_text(),
                SLURM_PROCID="0",
                SLURM_LOCALID="0",
                SLURM_JOB_NUM_NODES="1",
                SLURM_NTASKS="8",
                OF3_TRIANGLE_BACKEND="cueq",
                OF3_SHARED_GRAPH_LOOP="1",
                OF3_TRAIN_SEED="42",
                MODE="off",
                STOP="400",
                RUNTIME="8399",
                OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
            )
            result = subprocess.run(
                [sys.executable, "-B", "-S", "-", str(run / "runner.yaml")],
                cwd=self.root,
                text=True,
                env=env,
                capture_output=True,
                input=inspect.getsource(exercise_rank) + "\nexercise_rank()\n",
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def execute(self, side=None, *, swap=False):
        if side:
            folder, run = self.arms[side]
            args = [
                "-m",
                "scripts.openbind.profiling.zip_index",
                run,
                folder,
                "clean-1",
            ]
            code = None
        else:
            roles = zip_index.SIDES[::-1] if swap else zip_index.SIDES
            args = ["-", *(str(self.jobs[s]) for s in roles)]
            code = Path(zip_index.__file__).read_text()
        return subprocess.run(
            [sys.executable, "-B", "-S", *args],
            cwd=self.root,
            text=True,
            env=dict(PYTHONPATH=f"{side or 'candidate'}/src"),
            input=code,
            capture_output=True,
        )

    def test_worker_and_private_export(self):
        for side in zip_index.SIDES:
            result = self.execute(side)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in ("private", "sha256", "example", "draws", "rank-"):
            self.assertNotIn(token, result.stdout)
        data = json.loads(result.stdout)
        self.assertIs(data["index_receiver_384"], True)
        self.assertIs(data.get("index_first"), True if self.index_first else None)
        self.assertEqual(data["matched_samples"], 1600)
        self.assertEqual(data["comparison"]["throughput_pct"], 25)
        for i, side in enumerate(zip_index.SIDES):
            row = data[side]
            self.assertEqual(row["job"], self.jobs[side])
            self.assertEqual(row["first_batch_group_calls"], i * 8)
            self.assertEqual(row["receiver"]["warmup"]["deliveries"], 160)
            self.assertEqual(row["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(row["resources"]["max_open_fds"], 107)
            self.assertEqual(row["preclip"]["count"], 1600)
            self.assertEqual(row["worker_peak_kib"], 1031)

    def test_reject_missing_or_bad_deliveries_on_either_arm(self):
        for side, (attempt, run) in self.arms.items():
            folder = attempt / "rank-7"
            receiver = folder / "receiver.json"
            for path, old, new in (
                (receiver, '"ordinal": 200', '"ordinal": 199'),
                (receiver, '"prefetch": 12', '"prefetch": 8'),
                (folder / "resource-check.json", '"fds": 107', '"fds": 106'),
                (run / "dispatch.json", "_TokenReplay.run", "wrong"),
            ):
                with self.subTest(side=side, path=path), replaced(path, old, new):
                    result = self.execute(side)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(result.stdout)
            absent = receiver.with_suffix(".missing")
            receiver.rename(absent)
            try:
                self.assertNotEqual(self.execute().returncode, 0)
            finally:
                absent.rename(receiver)


class IndexFirstTests(IndexReceiverTests):
    """Exercise both staged wrappers and the same role checks in reverse order."""

    index_first = True

    def test_opt_in_only(self):
        cli = [
            sys.executable,
            "-B",
            "-S",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--zip-wide-12",
            "--zip-index-pair",
            "--index-first",
        ]
        for extra in (
            ["--node", "worker-2"],
            ["--zip-index-receiver"],
            ["--zip-index-receiver", "--node", "auto"],
            ["--zip-index-receiver", "--node", "worker-2,worker-3"],
            ["--zip-index-receiver", "--node", "worker-2", "--receiver-first"],
            ["--zip-index-receiver", "--node", "worker-2", "--train-seed", "43"],
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(cli + extra, capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        for receiver, first in ((False, True), (True, 1)):
            with self.assertRaises(ValueError):
                rerun.prepare(
                    self.root,
                    "S01",
                    rerun.BASE,
                    1,
                    turbo_runtime=8399,
                    zip_wide_12=True,
                    zip_index_pair=True,
                    zip_index_receiver=receiver,
                    index_first=first,
                )

        ordinary = dict(self.plan, jobs=zip_index.JOBS)
        del ordinary["index_first"]
        zip_index.validate_plan(ordinary, receiver=True)
        with self.assertRaises(ValueError):
            zip_index.validate_plan(ordinary | dict(index_first=True), receiver=True)
        sync = dict(self.plan)
        for key in (
            "index_receiver_384",
            "index_receiver_rank_sha256",
            "receiver_sha256",
        ):
            del sync[key]
        with self.assertRaises(ValueError):
            zip_index.validate_plan(sync)

    def test_dependency_matches_first_submission(self):
        # Check the launcher gate directly, before any real submission.
        first, second = (self.root / side for side in self.order)
        original = self.ledger.read_text()
        first_line = original.splitlines(keepends=True)[0]
        with replaced(self.ledger, original, first_line):
            zip_index.check_dependency(self.root, second, "95001")
            for side, after in (
                (first, ""),
                (first, "95001"),
                (second, ""),
                (second, "0"),
                (second, "95002"),
                (second, "95001:95002"),
                (self.root / "third", "95001"),
            ):
                with (
                    self.subTest(side=side, after=after),
                    self.assertRaises(ValueError),
                ):
                    zip_index.check_dependency(self.root, side, after)
            with (
                replaced(self.arms["candidate"][0] / "id", "95001", "95002"),
                self.assertRaises(ValueError),
            ):
                zip_index.check_dependency(self.root, second, "95001")

    def test_reject_role_or_ledger_reversal(self):
        wrong = self.execute(swap=True)
        self.assertNotEqual(wrong.returncode, 0)
        self.assertEqual(wrong.stdout, "")
        original = self.ledger.read_text()
        with replaced(self.ledger, original, "".join(original.splitlines(True)[::-1])):
            wrong = self.execute()
            self.assertNotEqual(wrong.returncode, 0)
            self.assertEqual(wrong.stdout, "")
            self.assertNotIn(str(self.root), wrong.stderr)
