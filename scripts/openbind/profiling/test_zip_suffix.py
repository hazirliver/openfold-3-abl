"""Offline launch rehearsal and synthetic receipts for the 384 suffix pair."""

import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    graph_depth,
    rerun,
    zip_compare,
    zip_index,
    zip_receive,
    zip_suffix,
    zip_suffix_rank,
)
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_index import arm


def calls(side):
    suffix = side == "candidate"
    return {
        graph_depth.GRAPH: 20,
        graph_depth.CLIP: 1,
        "_cueq_triangle_attn": 344 if suffix else 376,
        "_cueq_triangle_mult": 296 if suffix else 328,
        "_attention": 418 if suffix else 434,
        "_combine_projections": 48,
    }


def marker(rank):
    return (
        f"OF3_CKPT_SUFFIX rank={rank} tokens=384 blocks=48 "
        "checkpointed=32 retained=16\n"
    )


class SuffixTests(unittest.TestCase):
    receiver = False
    suffix_first = False
    scheduled = False
    cli = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "S01",
        "--zip-suffix-pair",
    ]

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
            zip_suffix_pair=True,
            zip_suffix_receiver=cls.receiver,
            zip_suffix_gc=cls.scheduled,
            suffix_first=cls.suffix_first,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        (root / "submission").mkdir()
        cls.order = zip_suffix.SIDES[::-1] if cls.suffix_first else zip_suffix.SIDES
        cls.jobs = {side: 95001 + i for i, side in enumerate(cls.order)}
        (root / "submission/ids").write_text(
            "".join(f"{side} clean-1 {job}\n" for side, job in cls.jobs.items())
        )
        cls.arms = {}
        for side, seconds in (("baseline", 5), ("candidate", 4)):
            attempt, run, obs = arm(root, side, cls.jobs[side], seconds)
            cls.arms[side] = attempt, run, obs
            write(run / "dispatch.json", calls(side))
            if cls.receiver:
                for rank in range(8):
                    folder = attempt / f"rank-{rank}"
                    folder.mkdir()
                    row = record(rank, 200)
                    row["deliveries"]["prefetch"] = 12
                    write(folder / "receiver.json", row)
                    write(folder / "resource-check.json", row["resources"])
                    if cls.scheduled:
                        counts = sample(rank, True)
                        # Automatic collections can vary. The first terminal
                        # drain may find objects, the second must find none.
                        counts["counts"][-1][1] += int(side == "baseline")
                        counts["counts"][-1][2] = rank + 1
                        write(folder / "gc-counts.json", counts)
        with (cls.arms["candidate"][0] / "job.log").open("a") as log:
            log.writelines(marker(r) for r in range(8))

    def test_plan_and_cli(self):
        result = subprocess.run(
            [*self.cli, "--zip-wide-12"], text=True, capture_output=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(
            zip_suffix.validate_plan(plan, receiver=self.receiver).depth, 12
        )
        with self.assertRaises(ValueError):
            zip_suffix.validate_plan(plan, receiver=not self.receiver)
        self.assertIs(plan["suffix_pair_384"], True)
        self.assertEqual(plan["suffix_rank_sha256"], rerun.ZIP_SUFFIX_RANK_SHA256)
        self.assertEqual("suffix_first" in plan, self.suffix_first)
        self.assertEqual("suffix_gc_sha256" in plan, self.scheduled)
        self.assertEqual("suffix_counts_sha256" in plan, self.scheduled)
        self.assertEqual(plan["jobs"], [[s, "clean-1", "off"] for s in self.order])
        self.assertEqual(plan["patch_sha256"], zip_suffix.PATCH)
        self.assertEqual(plan["changes"], {zip_suffix.SOURCE: zip_suffix.FILES})
        for other in (zip_compare, zip_receive, zip_index):
            with self.assertRaises(ValueError):
                other.validate_plan(plan)
        for change in (
            dict(changes={}),
            dict(suffix_pair_384=1),
            dict(index_pair_384=True),
            dict(index_first=True),
            dict(suffix_first=False),
            dict(suffix_first=1),
            dict(suffix_first="true"),
            dict(jobs=plan["jobs"][::-1]),
            dict(patch_sha256="a" * 64),
            dict(train_seed=43),
            dict(suffix_rank_sha256="b" * 64),
            dict(suffix_gc_sha256="a" * 64),
            dict(suffix_counts_sha256="a" * 64),
            dict(gc_counts_sha256=rerun.GC_COUNTS),
            dict(gc_schedule_sha256=rerun.GC_SCHEDULE),
            dict(
                manifests=plan["manifests"]
                | {"candidate/core": graph_depth.CORE["candidate"]}
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_suffix.validate_plan(plan | change, receiver=self.receiver)
        for flags in (
            [],
            ["--zip-stream"],
            ["--zip-wide-12", "--zip-index-pair"],
            ["--zip-wide-12", "--zip-receiver-pair"],
            ["--zip-wide-12", "--zip-norm-pair"],
            ["--zip-wide-12", "--pairs", "3"],
            ["--zip-wide-12", "--node", "a,b"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    subprocess.run([*self.cli, *flags], capture_output=True).returncode,
                    2,
                )

    def test_dry_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            shutil.copytree(
                self.root,
                root,
                copy_function=os.link,
                ignore=shutil.ignore_patterns("submission", "plan", "cueq-384-off.*"),
            )
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                check=True,
                capture_output=True,
            )
            commands = (root / "submission/commands").read_text().splitlines()
            self.assertEqual(len(commands), 2)
            self.assertNotIn("--dependency", commands[0])
            self.assertIn("--dependency=afterok:100", commands[1])
            self.assertIn("--kill-on-invalid-dep=yes", commands[1])
            self.assertEqual(
                (root / "submission/ids").read_text().splitlines(),
                [f"{s} clean-1 {100 + i}" for i, s in enumerate(self.order)],
            )
            for side, command in zip(self.order, commands, strict=True):
                self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
                self.assertIn("-t 00:45:00", command)
                attempt = compare_runs.attempt(root, side, "clean-1")
                job = (attempt / "job").read_text()
                entry = "zip_suffix_rank.py"
                if self.receiver:
                    entry = "zip_suffix_receiver_rank.py"
                if self.scheduled:
                    entry = "zip_suffix_gc_rank.py"
                self.assertEqual(
                    job.count("exec python scripts/openbind/profiling/" + entry), 1
                )
                self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
                check = "python -m scripts.openbind.profiling.zip_suffix "
                self.assertLess(job.index("check_audit.py"), job.index(check))
                self.assertLess(
                    job.index(check), job.index('touch "$ATTEMPT/verified"')
                )
                if self.receiver:
                    zip_suffix.check_receiver(attempt / "tools", self.plan)
                else:
                    self.assertFalse((attempt / "tools/queue_thread.py").exists())
                for old in (
                    "zip_index_rank.py",
                    "zip_norm_rank.py",
                    "zip_gc_rank.py",
                    "zip_gc_scheduled_rank.py",
                ):
                    self.assertFalse((attempt / "tools" / old).exists())
                for name in zip_suffix.SCHEDULE_FILES:
                    self.assertEqual(
                        (attempt / "tools" / name).is_file(), self.scheduled
                    )
                    if name != entry:
                        self.assertNotIn(
                            "exec python scripts/openbind/profiling/" + name, job
                        )

    def test_staged_sources(self):
        zip_suffix.stage(self.root, self.plan)
        for name, before in (
            ("candidate.patch", "OF3_CKPT_SUFFIX"),
            ("baseline/src/" + zip_compare.WIDE_PROOF, "9330"),
            ("candidate/src/" + zip_suffix.SOURCE, "OF3_CKPT_SUFFIX"),
            ("baseline/src/scripts/openbind/profiling/zip_suffix_rank.py", "native"),
        ):
            with (
                self.subTest(name=name),
                replaced(self.root / name, before, "bad"),
                self.assertRaises(ValueError),
            ):
                zip_suffix.stage(self.root, self.plan)

    def test_only_expected_dispatch_differences(self):
        common = {
            graph_depth.GRAPH: 20,
            graph_depth.CLIP: 1,
            "_combine_projections": 48,
        }
        for side in self.arms:
            raw = calls(side)
            self.assertEqual(zip_suffix.dispatch_counts(raw, side), common)
            self.assertEqual(raw, calls(side))
            for key, value in raw.items():
                for invalid in (
                    raw | {key: value - 1},
                    {k: v for k, v in raw.items() if k != key},
                ):
                    with (
                        self.subTest(side=side, key=key),
                        self.assertRaises(ValueError),
                    ):
                        zip_suffix.dispatch_counts(invalid, side)
            with self.assertRaises(ValueError):
                zip_suffix.dispatch_counts(raw | {graph_depth.CLIP: True}, side)
            with self.assertRaises(ValueError):
                zip_suffix.dispatch_counts(raw | {zip_index.CALL: 8}, side)

    def execute(self, side=None, *, swap=False):
        if side is None:
            roles = zip_suffix.SIDES[::-1] if swap else zip_suffix.SIDES
            args = ["-", *(str(self.jobs[s]) for s in roles)]
            code = Path(zip_suffix.__file__).read_text()
        else:
            attempt, run, _ = self.arms[side]
            args = [
                "-m",
                "scripts.openbind.profiling.zip_suffix",
                str(run),
                str(attempt),
                "clean-1",
            ]
            code = None
        return subprocess.run(
            [sys.executable, "-B", "-S", *args],
            cwd=self.root,
            text=True,
            input=code,
            env=dict(os.environ, PYTHONPATH=f"{side or 'candidate'}/src"),
            capture_output=True,
        )

    def test_postcheck_and_extraction(self):
        for side in (*self.arms, None):
            result = self.execute(side)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private", result.stdout)
        self.assertNotIn("sha256", result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual(row["matched_samples"], 1600)
        self.assertEqual(row["suffix_smoke_job"], 9034)
        self.assertEqual("suffix_first" in row, self.suffix_first)
        self.assertEqual("suffix_gc" in row, self.scheduled)
        if self.scheduled:
            self.assertIs(row["suffix_gc"], True)
        if self.suffix_first:
            self.assertIs(row["suffix_first"], True)
        self.assertEqual("suffix_receiver_384" in row, self.receiver)
        if self.receiver:
            self.assertIs(row["suffix_receiver_384"], True)
        for side in self.arms:
            detail = row[side]
            self.assertEqual(detail["job"], self.jobs[side])
            raw = calls(side)
            self.assertEqual(
                detail["retained_blocks"], 16 if side == "candidate" else 0
            )
            self.assertEqual(detail["first_batch_attention"], raw["_attention"])
            self.assertEqual(
                detail["first_batch_cueq_attention"], raw["_cueq_triangle_attn"]
            )
            self.assertEqual(
                detail["first_batch_cueq_multiply"], raw["_cueq_triangle_mult"]
            )
            self.assertEqual(detail["peak_allocated_bytes"], 123)
            self.assertEqual(detail["peak_reserved_bytes"], 256)
            self.assertEqual(detail["clip_count"], 0)
            self.assertEqual("receiver" in detail, self.receiver)
            self.assertEqual("gen2" in detail, self.scheduled)
            if self.scheduled:
                self.assertEqual(
                    detail["gen2"],
                    dict(
                        explicit=128,
                        total=136 if side == "baseline" else 128,
                        residual=0,
                    ),
                )
            self.assertEqual(detail["hardware"]["limit_w"], 700)
            self.assertEqual(detail["worker_peak_kib"], 1031)
            if self.receiver:
                self.assertEqual(detail["receiver"]["warmup"]["deliveries"], 160)
                self.assertEqual(detail["receiver"]["timed"]["deliveries"], 1440)
                self.assertEqual(detail["resources"]["max_open_fds"], 107)
                self.assertEqual(detail["preclip"]["count"], 1600)
                self.assertEqual(
                    detail["preclip"]["maximum"], detail["peak_preclip_norm"]
                )
                self.assertEqual(
                    detail["preclip"]["above_threshold"], detail["clip_count"]
                )
        self.assertEqual(row["comparison"]["throughput_pct"], 25)
        self.assertEqual(row["comparison"]["seconds_saved_per_update"], 1)
        self.assertEqual(row["candidate"]["hardware"]["tokens_s"], 602)

    def test_reject_bad_receipts(self):
        control = self.arms["baseline"][0]
        attempt, run, _ = self.arms["candidate"]
        log = attempt / "job.log"
        for path, before, after in (
            (log, marker(7), ""),
            (log, marker(7), marker(0)),
            (log, marker(7), marker(7) * 2),
            (log, "retained=16", "retained=8"),
            (control / "job.log", "OF3_PREFETCH", marker(0) + "OF3_PREFETCH"),
            (
                run / "dispatch.json",
                '"_cueq_triangle_attn": 344',
                '"_cueq_triangle_attn": 376',
            ),
            (control / "zip-stream/candidate-0-44.json", '"count": 44', '"count": 45'),
            (control / "audit.json", "audit-8047", "audit-8050"),
            (
                run / "metrics/rank-00007.jsonl",
                '"peak_reserved_bytes": 256',
                '"peak_reserved_bytes": 122',
            ),
            (self.root / "submission/ids", "95001", "95003"),
        ):
            with self.subTest(path=path, after=after), replaced(path, before, after):
                result = self.execute()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("ZIP suffix verification failed", result.stderr)
                self.assertNotIn("private", result.stderr)

    def test_same_decoder_both_roles(self):
        for side, (attempt, run, obs) in self.arms.items():
            spec = importlib.util.spec_from_file_location(
                "_staged_worker",
                attempt.parent / "src/scripts/openbind/profiling/zip_worker.py",
            )
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            config = worker._config
            with patch.dict(
                os.environ,
                RUN_KEY="clean-1",
                PAIR_ROOT=str(self.root),
                C=str(attempt.parent),
                ATTEMPT=str(attempt),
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
                OF3_OBSERVE=str(obs),
            ):
                path = run / "runner.yaml"
                self.assertEqual(config(path), (attempt, side, 0))
                seen = []
                pilot = SimpleNamespace(
                    main=lambda target, w=worker, out=seen: out.append(
                        w._config(target)
                    )
                )
                zip_suffix_rank.run(path, pilot, worker)
                self.assertEqual(seen, [(attempt, "candidate", 0)])
                with (
                    patch.dict(os.environ, OF3_OBSERVE="wrong"),
                    self.assertRaises(ValueError),
                ):
                    zip_suffix_rank.run(path, pilot, worker)
                self.assertIs(worker._config, config)
                if self.receiver and not self.scheduled:
                    result = subprocess.run(
                        [sys.executable, "-B", "-S", "-", str(path)],
                        env=dict(os.environ, PYTHONPATH=f"{side}/src"),
                        cwd=self.root,
                        text=True,
                        capture_output=True,
                        input=inspect.getsource(exercise_rank) + "\nexercise_rank()\n",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_reject_undeclared_observers(self):
        folder = self.arms["baseline"][0] / "rank-0"
        folder.mkdir(exist_ok=True)
        names = ["gc-schedule", "trainer-gc"]
        if not self.scheduled:
            names.append("gc-counts")
        for name in names:
            path = folder / f"{name}.json"
            with self.subTest(name=name):
                self.assertFalse(path.exists())
                write(path, sample(0, True))
                try:
                    self.assertNotEqual(self.execute("baseline").returncode, 0)
                finally:
                    path.unlink()


def exercise_rank():
    """Run the staged decoder role and background handoff with a stub pilot."""
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.openbind.profiling import zip_suffix_receiver_rank as entry
    from scripts.openbind.profiling import zip_worker

    path = Path(sys.argv[1])
    original = zip_worker._config(path)
    attempt, side, rank = original
    assert side == Path(os.environ["C"]).name and rank == 0
    metrics = object()
    routed = []

    def main(target):
        assert target == path and zip_worker._config(path) == (attempt, "candidate", 0)
        routed.append("pilot")

    def receive(target, rank, role, directory, observed, pilot, queue):
        assert role == "candidate-receive" and rank == 0
        assert directory == attempt / "rank-0" and observed is metrics
        assert queue is entry.queue_thread
        routed.append("receiver")
        pilot.main(target)

    with patch.object(entry.receive_rank, "run", receive):
        entry.run(path, SimpleNamespace(main=main), zip_worker, metrics)
    assert routed == ["receiver", "pilot"]
    assert zip_worker._config(path) == original


class SuffixReceiverTests(SuffixTests):
    receiver = True
    cli = [*SuffixTests.cli, "--zip-suffix-receiver"]

    def test_pinned_receiver_only(self):
        self.assertIs(self.plan["suffix_receiver_384"], True)
        self.assertEqual(self.plan["receiver_sha256"], rerun.ZIP_RECEIVER_SHA256)
        for change in (
            dict(suffix_receiver_384=1),
            dict(suffix_receiver_rank_sha256=rerun.ZIP_SUFFIX_RANK_SHA256),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(index_receiver_384=True),
            dict(receiver_first=True),
            dict(gc_rank_sha256="a" * 64),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_suffix.validate_plan(self.plan | change, receiver=True)
        for side in self.arms:
            tools = self.root / side / "src/scripts/openbind/profiling"
            for name in (
                "queue_thread.py",
                "receive_rank.py",
                "zip_suffix_receiver_rank.py",
            ):
                with (
                    self.subTest(side=side, name=name),
                    replaced(tools / name, '"""', '\n"""'),
                    self.assertRaises(ValueError),
                ):
                    zip_suffix.check_receiver(tools, self.plan)

    def test_dependency(self):
        ledger = self.root / "submission/ids"
        first, second = self.order
        with replaced(ledger, f"{second} clean-1 95002\n", ""):
            zip_suffix.check_dependency(self.root, self.root / second, "95001")
            for side, after in (
                (first, ""),
                (first, "95001"),
                (second, ""),
                (second, "95002"),
                (second, "0"),
                (second, "95001:95002"),
                ("third", "95001"),
            ):
                with (
                    self.subTest(side=side, after=after),
                    self.assertRaises(ValueError),
                ):
                    zip_suffix.check_dependency(self.root, self.root / side, after)
            for path, before, after in (
                (self.arms[first][0] / "id", "95001", "95002"),
                (ledger, first, second),
                (ledger, "clean-1", "clean-2"),
            ):
                with replaced(path, before, after), self.assertRaises(ValueError):
                    zip_suffix.check_dependency(self.root, self.root / second, "95001")

    def test_reject_missing_or_changed_background_evidence(self):
        for side, (attempt, _, _) in self.arms.items():
            folder = attempt / "rank-7"
            receiver = folder / "receiver.json"
            for path, before, after in (
                (receiver, '"ordinal": 200', '"ordinal": 199'),
                (receiver, '"prefetch": 12', '"prefetch": 8'),
                (folder / "resource-check.json", '"fds": 107', '"fds": 106'),
            ):
                with self.subTest(side=side, path=path), replaced(path, before, after):
                    result = self.execute(side)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(result.stdout)
            absent = receiver.with_suffix(".missing")
            receiver.rename(absent)
            try:
                self.assertNotEqual(self.execute(side).returncode, 0)
            finally:
                absent.rename(receiver)


class SuffixFirstTests(SuffixReceiverTests):
    suffix_first = True
    cli = [*SuffixReceiverTests.cli, "--suffix-first", "--node", "worker-2"]

    def test_opt_in_only(self):
        cli = [*SuffixTests.cli, "--zip-wide-12", "--suffix-first"]
        for extra in (
            ["--node", "worker-2"],
            ["--zip-suffix-receiver"],
            ["--zip-suffix-receiver", "--node", "auto"],
            ["--zip-suffix-receiver", "--node", "worker-2,worker-3"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--index-first"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--receiver-first"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--turbo-smoke"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--train-seed", "43"],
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
                    zip_suffix_pair=True,
                    zip_suffix_receiver=receiver,
                    suffix_first=first,
                )

        ordinary = dict(self.plan, jobs=zip_suffix.JOBS)
        del ordinary["suffix_first"]
        zip_suffix.validate_plan(ordinary, receiver=True)
        with self.assertRaises(ValueError):
            zip_suffix.validate_plan(ordinary | dict(suffix_first=True), receiver=True)
        sync = dict(self.plan)
        for key in (
            "suffix_receiver_384",
            "suffix_receiver_rank_sha256",
            "receiver_sha256",
        ):
            del sync[key]
        with self.assertRaises(ValueError):
            zip_suffix.validate_plan(sync)

    def test_extraction_rejects_swapped_roles_or_submission_order(self):
        wrong = self.execute(swap=True)
        self.assertNotEqual(wrong.returncode, 0)
        self.assertEqual(wrong.stdout, "")
        ledger = self.root / "submission/ids"
        original = ledger.read_text()
        with replaced(ledger, original, "".join(original.splitlines(True)[::-1])):
            wrong = self.execute()
            self.assertNotEqual(wrong.returncode, 0)
            self.assertEqual(wrong.stdout, "")
            self.assertNotIn(str(self.root), wrong.stderr)


class SuffixGCTests(SuffixReceiverTests):
    scheduled = True
    cli = [*SuffixReceiverTests.cli, "--zip-suffix-gc", "--node", "worker-2"]

    def test_schedule_guards(self):
        self.assertEqual(self.plan["suffix_gc_sha256"], rerun.ZIP_SUFFIX_GC_RANK_SHA256)
        self.assertEqual(self.plan["suffix_counts_sha256"], rerun.GC_COUNTS)
        for key in (
            "suffix_gc_sha256",
            "suffix_counts_sha256",
            "suffix_receiver_384",
            "suffix_receiver_rank_sha256",
        ):
            bad = dict(self.plan)
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                zip_suffix.validate_plan(bad, receiver=True)
        for side in self.arms:
            tools = self.root / side / "src/scripts/openbind/profiling"
            for name in zip_suffix.SCHEDULE_FILES:
                with (
                    self.subTest(side=side, name=name),
                    replaced(tools / name, '"""', '\n"""'),
                    self.assertRaises(ValueError),
                ):
                    zip_suffix.check_receiver(tools, self.plan)
        cli = [*SuffixTests.cli, "--zip-wide-12", "--zip-suffix-gc"]
        for extra in (
            ["--node", "worker-2"],
            ["--zip-suffix-receiver"],
            ["--zip-suffix-receiver", "--node", "worker-11"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--zip-gc-clean"],
            ["--zip-suffix-receiver", "--node", "worker-2", "--zip-gc-observe"],
        ):
            with self.subTest(extra=extra):
                self.assertEqual(
                    subprocess.run(cli + extra, capture_output=True).returncode, 2
                )

    def test_complete_schedule_and_drains(self):
        for side, (attempt, _, _) in self.arms.items():
            path = attempt / "rank-7/gc-counts.json"
            original = path.read_text()
            for last in ([], [1], [1, 1]):
                bad = json.loads(original)
                bad["counts"][-1][2:] = last
                with (
                    self.subTest(side=side, last=last),
                    replaced(path, original, json.dumps(bad)),
                ):
                    for result in (self.execute(side), self.execute()):
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse(result.stdout)
            for before, after in (
                ('"rank": 7', '"rank": 6'),
                ('"scheduled": true', '"scheduled": false'),
                ("[232, 6, 0]", "[232, 5, 0]"),
                ("[232, 6, 0]", "[233, 6, 0]"),
                ("[2000, 10, 10]", "[700, 10, 10]"),
            ):
                with (
                    self.subTest(side=side, after=after),
                    replaced(path, before, after),
                ):
                    self.assertNotEqual(self.execute(side).returncode, 0)
            moved = path.with_suffix(".missing")
            path.rename(moved)
            try:
                self.assertNotEqual(self.execute(side).returncode, 0)
                path.symlink_to(moved.name)
                self.assertNotEqual(self.execute().returncode, 0)
            finally:
                moved.replace(path)


class SuffixGCFirstTests(SuffixFirstTests):
    scheduled = True
    cli = [*SuffixFirstTests.cli, "--zip-suffix-gc"]
