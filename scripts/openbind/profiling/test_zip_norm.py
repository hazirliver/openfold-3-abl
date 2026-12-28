"""Local synthetic receipts for the 384 normalization pair and its rank hook."""

import importlib.util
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
    rerun,
    zip_compare,
    zip_index,
    zip_norm,
    zip_norm_rank,
    zip_receive,
)
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_index import arm


class NormPairTest(unittest.TestCase):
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
            zip_norm_pair=True,
            turbo_runtime=8399,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "baseline clean-1 95001\ncandidate clean-1 95002\n"
        )
        cls.control = arm(root, "baseline", 95001, 5)
        cls.candidate = arm(root, "candidate", 95002, 4)
        # Reuse the synchronous native ZIP fixture with the new dispatch.
        for receipt in (cls.control, cls.candidate):
            path = receipt[1] / "dispatch.json"
            calls = zip_norm.graph.read(path)
            if receipt == cls.candidate:
                del calls[zip_index.CALL]
                calls.update(zip_norm.CALLS)
            write(path, calls | {"_attention": 800, "_combine_projections": 48})

    def test_plan_and_single_source_delta(self):
        plan = self.plan
        original = json.dumps(plan)
        self.assertEqual(zip_norm.validate_plan(plan).depth, 12)
        self.assertEqual(json.dumps(plan), original)
        self.assertEqual(plan["jobs"], zip_norm.JOBS)
        self.assertEqual(plan["changes"], {zip_norm.SOURCE: zip_norm.FILES})
        self.assertEqual(plan["patch_sha256"], zip_norm.PATCH)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.NORM384_CORE)
        self.assertEqual(
            zip_norm.stage(self.root, plan),
            zip_compare.proof(self.root / "baseline/src", "zip-wide-12"),
        )
        for mode in (zip_index, zip_receive, zip_compare):
            with self.subTest(mode=mode.__name__), self.assertRaises(ValueError):
                mode.validate_plan(plan)
        for change in (
            dict(norm_pair_384=1),
            dict(index_pair_384=True),
            dict(receiver_pair_384=True),
            dict(norm384_probe_sha256=rerun.NORM384_PROBE_SHA),
            dict(experiment="zip-stream"),
            dict(jobs=plan["jobs"][::-1]),
            dict(jobs=zip_norm.graph.JOBS),
            dict(grad_sha256="a" * 64),
            dict(norm_rank_sha256=rerun.ZIP_INDEX_RANK_SHA256),
            dict(patch_sha256=rerun.NORM384_PATCH),
            dict(changes={zip_index.SOURCE: zip_index.FILES}),
            dict(expected_calls=plan["expected_calls"] + [rerun.GRAD_CALL]),
            dict(manifests=plan["manifests"] | {"candidate/core": zip_index.CORE}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_norm.validate_plan(plan | change)

    def test_reject_changed_sources(self):
        for name, before in (
            ("candidate.patch", "_PairLayerNorm"),
            ("baseline/src/" + zip_compare.WIDE_PROOF, "9330"),
            ("candidate/src/" + zip_norm.SOURCE, "_PairLayerNorm"),
            ("baseline/src/scripts/openbind/profiling/zip_norm_rank.py", "native"),
            ("candidate/src/scripts/openbind/profiling/pair_norm_grad.py", "torch"),
        ):
            with (
                self.subTest(name=name),
                replaced(self.root / name, before, "changed"),
                self.assertRaises(ValueError),
            ):
                zip_norm.stage(self.root, self.plan)

    def test_cli_scope(self):
        cli = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--zip-norm-pair",
        ]
        result = subprocess.run(
            [*cli, "--zip-wide-12"], capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertIn("baseline clean-1 100\ncandidate clean-1 101", result.stdout)
        self.assertIn("Local rehearsal only", result.stdout)
        for flags in (
            [],
            ["--zip-stream"],
            ["--zip-wide-12", "--zip-index-pair"],
            ["--zip-wide-12", "--zip-receiver-pair"],
            ["--zip-wide-12", "--pairs", "3"],
            ["--zip-wide-12", "--experiment", "pair-grad"],
            ["--zip-wide-12", "--node", "a,b"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    subprocess.run([*cli, *flags], capture_output=True).returncode, 2
                )

    def test_simulated_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = shutil.copytree(
                self.root,
                Path(tmp) / "trial",
                copy_function=os.link,
                ignore=shutil.ignore_patterns(
                    "submission", "plan", "cueq-384-off.*", "runs", "observations"
                ),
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
            self.assertFalse((root / "submission/profiles").exists())
            for side, command in zip(zip_norm.SIDES, commands, strict=True):
                self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
                self.assertIn("-t 00:45:00", command)
                attempt = Path((root / side / "plan/clean-1").read_text().strip())
                job = (attempt / "job").read_text()
                entry = "exec python scripts/openbind/profiling/zip_norm_rank.py"
                check = "python -m scripts.openbind.profiling.zip_norm "
                self.assertEqual(job.count(entry), 1)
                self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
                self.assertLess(job.index("check_audit.py"), job.index(check))
                self.assertLess(
                    job.index(check), job.index('touch "$ATTEMPT/verified"')
                )
                for name in ("zip_index_rank", "queue_thread", "norm384_probe"):
                    self.assertFalse((attempt / f"tools/{name}.py").exists())

    def execute(self, receipt=None):
        if receipt is None:
            args = ["-", "95001", "95002"]
            code = Path(zip_norm.__file__).read_text()
        else:
            folder, run, _ = receipt
            args = [
                "-m",
                "scripts.openbind.profiling.zip_norm",
                str(run),
                str(folder),
                "clean-1",
            ]
            code = None
        return subprocess.run(
            [sys.executable, "-B", "-S", *args],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            text=True,
            input=code,
            capture_output=True,
        )

    def reject(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("ZIP normalization verification failed", result.stderr)
        self.assertNotIn("private", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)

    def test_individual_workers_and_anonymous_result(self):
        for receipt in (self.control, self.candidate):
            marker = receipt[0] / "verified"
            marker.unlink()
            try:
                worker = self.execute(receipt)
                self.assertEqual(worker.returncode, 0, worker.stderr)
                self.assertEqual(worker.stdout, "")
                self.assertFalse(marker.exists())
                self.reject(self.execute())
            finally:
                marker.touch()
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "example", "sha256", "rank-00000", str(self.root)):
            self.assertNotIn(marker, result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual(row["matched_samples"], 1600)
        self.assertEqual(row["timed_updates"], 180)
        self.assertEqual(row["baseline"]["first_batch_fused_calls"], 0)
        self.assertEqual(row["candidate"]["first_batch_fused_calls"], 492)
        self.assertEqual(row["candidate"]["first_batch_ordered_path_calls"], 468)
        self.assertEqual(row["baseline"]["preclip"]["count"], 1600)
        self.assertEqual(row["comparison"]["throughput_pct"], 25)
        self.assertEqual(row["comparison"]["mean_abs_mean_loss_delta"], 0)
        self.assertEqual(row["candidate"]["valid_tokens_per_second"], 602)
        self.assertEqual(row["candidate"]["power"]["limit_w"], 700)

    def test_reject_unverified_or_inconsistent_receipts(self):
        for path, before, after in (
            (self.control[0] / "audit.json", "audit-8047", "audit-8050"),
            (self.control[0] / "job.log", "depth=12", "depth=8"),
            (self.control[2] / "gpu-00003.json", "[221, 107]", "[221, 108]"),
            (self.control[1] / "dispatch.json", ": 376", ": 375"),
            (self.candidate[1] / "dispatch.json", ": 468", ": 467"),
            (self.candidate[1] / "dispatch.json", "_attention", zip_index.CALL),
            (self.candidate[0] / "node", "private", "another"),
            (self.root / "submission/ids", "95001", "95003"),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                self.reject(self.execute())
        p = self.candidate[0] / "rank-0"
        p.mkdir()
        try:
            write(p / "receiver.json", {})
            self.reject(self.execute(self.candidate))
        finally:
            (p / "receiver.json").unlink()
            p.rmdir()

    def test_same_total_changed_rank_traffic(self):
        folder = self.candidate[0] / "zip-stream"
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
            self.assertEqual(self.execute(self.candidate).returncode, 0)
            self.reject(self.execute())

    def test_only_treatment_calls_can_differ(self):
        for side, change in (
            ("baseline", {rerun.GRAD_CALL: 0}),
            ("candidate", {rerun.DIRECT_CALL: 468}),
            ("candidate", {rerun.NORM_CALL: 492.0}),
            ("candidate", {zip_index.CALL: 8}),
            ("candidate", {zip_norm.graph.CLIP: True}),
        ):
            calls = zip_norm.COMMON | (zip_norm.CALLS if side == "candidate" else {})
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_norm.dispatch_counts(calls | change, side)
        with replaced(self.candidate[1] / "dispatch.json", ": 800", ": 801"):
            self.assertEqual(self.execute(self.candidate).returncode, 0)
            self.reject(self.execute())

    def test_native_decoder_and_scoped_hooks(self):
        class Dispatch:
            def on_train_start(self, trainer, module):
                self.hooks = []
                self.expected = list(self_plan["expected_calls"])

            def _instrument(self, source, name, key):
                self.hooks.append((source, name, key))

        self_plan = self.plan
        for attempt, run, obs in (self.control, self.candidate):
            side = attempt.parent.name
            source = SimpleNamespace()
            if side == "candidate":
                source._PairLayerNorm = object()
            spec = importlib.util.spec_from_file_location(
                "_staged_worker",
                attempt.parent / "src/scripts/openbind/profiling/zip_worker.py",
            )
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            config = worker._config
            dispatch = SimpleNamespace(DispatchCounts=Dispatch)
            for rank in (0, 3):
                env = dict(
                    RUN_KEY="clean-1",
                    PAIR_ROOT=str(self.root),
                    C=str(attempt.parent),
                    ATTEMPT=str(attempt),
                    SLURM_JOB_ID=(attempt / "id").read_text(),
                    SLURM_PROCID=str(rank),
                    SLURM_LOCALID=str(rank),
                    SLURM_JOB_NUM_NODES="1",
                    SLURM_NTASKS="8",
                    OF3_TRIANGLE_BACKEND="cueq",
                    OF3_SHARED_GRAPH_LOOP="1",
                    OF3_TRAIN_SEED="42",
                    MODE="off",
                    STOP="400",
                    RUNTIME="8399",
                    OF3_OBSERVE=str(obs),
                )
                with (
                    patch.dict(os.environ, env),
                    patch.object(zip_norm_rank, "import_module", return_value=source),
                ):
                    path = run / "runner.yaml"
                    pilot = SimpleNamespace(main=self.check_hooks)
                    self.worker, self.dispatch = worker, dispatch
                    self.attempt, self.rank, self.source = attempt, rank, source
                    self.assertEqual(config(path), (attempt, side, rank))
                    zip_norm_rank.run(path, pilot, dispatch, worker)
                    with (
                        patch.dict(os.environ, OF3_OBSERVE="wrong"),
                        self.assertRaises(ValueError),
                    ):
                        zip_norm_rank.run(path, pilot, dispatch, worker)
                    wrong = SimpleNamespace()
                    if side == "baseline":
                        wrong._PairLayerNorm = object()
                    with (
                        patch.object(
                            zip_norm_rank, "import_module", return_value=wrong
                        ),
                        self.assertRaises(ValueError),
                    ):
                        zip_norm_rank.run(path, pilot, dispatch, worker)
                self.assertIs(worker._config, config)
                self.assertIs(dispatch.DispatchCounts, Dispatch)

    def check_hooks(self, path):
        self.assertEqual(
            self.worker._config(path), (self.attempt, "candidate", self.rank)
        )
        observer = self.dispatch.DispatchCounts()
        observer.on_train_start(SimpleNamespace(is_global_zero=self.rank == 0), None)
        expected = self.plan["expected_calls"]
        if self.rank or self.attempt.parent.name == "baseline":
            self.assertEqual(observer.expected, expected)
            self.assertFalse(observer.hooks)
        else:
            self.assertEqual(observer.expected, expected + list(zip_norm.CALLS))
            self.assertEqual(
                observer.hooks,
                [
                    (self.source._PairLayerNorm, "_fused", rerun.NORM_CALL),
                    (self.source._PairLayerNorm, "_grad", rerun.GRAD_CALL),
                ],
            )
