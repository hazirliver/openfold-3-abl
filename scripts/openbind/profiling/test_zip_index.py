"""Local scheduler rehearsal and synthetic 384 index timing receipts."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    zip_compare,
    zip_index,
    zip_index_rank,
    zip_receive,
)
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_zip_compare import telemetry
from scripts.openbind.profiling.test_zip_results import counters


def arm(root, side, job, seconds):
    base = root / side
    attempt, run = fixture(base, zip_index.KEY, str(job), 12)
    (attempt / "node").write_text("private")
    counters(attempt, "candidate", zip_compare.proof(base / "src", "zip-wide-12"))
    audit = zip_index.graph.read(attempt / "audit.json")
    write(attempt / "audit.json", audit | {"audit": "audit-8047"})
    if side == "candidate":
        calls = zip_index.graph.read(run / "dispatch.json")
        write(run / "dispatch.json", calls | {zip_index.CALL: 8})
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
    for path in (run / "metrics").glob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows[1:-2]:
            row.update(seconds=seconds, peak_reserved_bytes=256)
        rows[-2]["timed_seconds"] = 180 * seconds
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(run / "summary.json", compare_runs.load_run(run)[0])
    obs = root / "observations" / f"{side}-clean-1"
    telemetry(obs, job, run)
    return attempt, run, obs


class IndexTests(unittest.TestCase):
    cli = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "S01",
        "--zip-index-pair",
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
            zip_index_pair=True,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "baseline clean-1 95001\ncandidate clean-1 95002\n"
        )
        cls.control = arm(root, "baseline", 95001, 5)
        cls.candidate = arm(root, "candidate", 95002, 4)

    def test_plan_and_cli(self):
        result = subprocess.run(
            [*self.cli, "--zip-wide-12"], capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(zip_index.validate_plan(plan).depth, 12)
        self.assertEqual(plan["jobs"], zip_index.JOBS)
        self.assertEqual(plan["patch_sha256"], zip_index.PATCH)
        for verifier in (zip_compare.validate_plan, zip_receive.validate_plan):
            with self.assertRaises(ValueError):
                verifier(plan)
        for change in (
            dict(changes={}),
            dict(index_pair_384=1),
            dict(receiver_pair_384=True),
            dict(jobs=plan["jobs"][::-1]),
            dict(patch_sha256="a" * 64),
            dict(train_seed=43),
            dict(index_rank_sha256="b" * 64),
            dict(
                manifests=plan["manifests"]
                | {"candidate/core": zip_index.graph.CORE["candidate"]}
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                zip_index.validate_plan(plan | change)
        for flags in (
            [],
            ["--zip-stream"],
            ["--zip-wide-12", "--zip-receiver-pair"],
            ["--zip-wide-12", "--pairs", "3"],
            ["--zip-wide-12", "--node", "a,b"],
            ["--zip-wide-12", "--experiment", "group-index"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    subprocess.run([*self.cli, *flags], capture_output=True).returncode,
                    2,
                )

    def test_dry_jobs(self):
        import shutil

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
            for side, command in zip(zip_index.SIDES, commands, strict=True):
                self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
                self.assertIn("-t 00:45:00", command)
                attempt = compare_runs.attempt(root, side, "clean-1")
                job = (attempt / "job").read_text()
                self.assertEqual(
                    job.count(
                        "exec python scripts/openbind/profiling/zip_index_rank.py"
                    ),
                    1,
                )
                self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
                check = "python -m scripts.openbind.profiling.zip_index "
                self.assertLess(job.index("check_audit.py"), job.index(check))
                self.assertLess(
                    job.index(check), job.index('touch "$ATTEMPT/verified"')
                )
                self.assertFalse((attempt / "tools/queue_thread.py").exists())

    def test_preflight(self):
        snippet = (
            (self.root / "run_pair.sh")
            .read_text()
            .split("<<'PY' > submission/queue\n")[1]
            .split("\nPY\n")[0]
        )

        def run(**values):
            env = dict(
                PATH=os.environ["PATH"],
                STAGE=str(self.root.parents[1]),
                PARENT="parent-cueq-384-8051",
                RUNTIME="8399",
                AUDIT_384="audit-8047",
            )
            return subprocess.run(
                [sys.executable, "-B", "-"],
                input=snippet,
                cwd=self.root,
                env=env | values,
                capture_output=True,
                text=True,
            )

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                f"{s} clean-1 off cueq 384 0 232 238 400 1 8 0 42 1 0"
                for s in zip_index.SIDES
            ],
        )
        for key in ("PARENT", "RUNTIME", "AUDIT_384"):
            self.assertNotEqual(run(**{key: "wrong"}).returncode, 0)
        for name, before in (
            ("candidate.patch", "_split_ordered_groups"),
            ("plan.json", "clean-1"),
            ("baseline/src/" + zip_compare.WIDE_PROOF, "9330"),
            ("candidate/src/" + zip_index.SOURCE, "_split_ordered_groups"),
            ("baseline/src/scripts/openbind/profiling/zip_index_rank.py", "native"),
        ):
            with self.subTest(name=name), replaced(self.root / name, before, "bad"):
                self.assertNotEqual(run().returncode, 0)

    def execute(self, which=None):
        if which is None:
            args = ["-", "95001", "95002"]
            code = Path(zip_index.__file__).read_text()
        else:
            folder, run, _ = which
            args = [
                "-m",
                "scripts.openbind.profiling.zip_index",
                str(run),
                str(folder),
                "clean-1",
            ]
            code = None
        return subprocess.run(
            [sys.executable, "-B", "-S", *args],
            cwd=self.root,
            text=True,
            input=code,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            capture_output=True,
        )

    def test_postcheck_and_extraction(self):
        for which in (self.control, self.candidate, None):
            result = self.execute(which)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private", result.stdout)
        self.assertNotIn("sha256", result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual(row["matched_samples"], 1600)
        self.assertEqual(row["baseline"]["first_batch_group_calls"], 0)
        self.assertEqual(row["candidate"]["first_batch_group_calls"], 8)
        self.assertEqual(row["comparison"]["throughput_pct"], 25)
        self.assertEqual(row["comparison"]["seconds_saved_per_update"], 1)
        self.assertEqual(row["candidate"]["hardware"]["tokens_s"], 602)

    def test_reject_bad_receipts(self):
        for path, before, after in (
            (self.candidate[1] / "dispatch.json", "_split_ordered_groups", "wrong"),
            (
                self.control[0] / "zip-stream/candidate-0-44.json",
                '"count": 44',
                '"count": 45',
            ),
            (self.candidate[0] / "node", "private", "another"),
            (self.control[0] / "job.log", "depth=12", "depth=8"),
            (self.control[0] / "audit.json", "audit-8047", "audit-8050"),
            (self.root / "submission/ids", "95001", "95003"),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.execute()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("ZIP index verification failed", result.stderr)
                self.assertNotIn("private", result.stderr)

    def test_native_decoder_and_first_batch_hook(self):
        class Dispatch:
            def on_train_start(self, trainer, module):
                self.expected = []

            def _instrument(self, source, name, key):
                self.hook = (source, name, key)

        for side, (attempt, run, _) in zip(
            zip_index.SIDES, (self.control, self.candidate), strict=True
        ):
            source = SimpleNamespace()
            if side == "candidate":
                source._split_ordered_groups = object()

            dispatch = SimpleNamespace(DispatchCounts=Dispatch)
            spec = importlib.util.spec_from_file_location(
                "_staged_worker",
                attempt.parent / "src/scripts/openbind/profiling/zip_worker.py",
            )
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            config = worker._config

            def main(
                path,
                worker=worker,
                dispatch=dispatch,
                side=side,
                source=source,
                attempt=attempt,
            ):
                self.assertEqual(worker._config(path), (attempt, "candidate", 0))
                observer = dispatch.DispatchCounts()
                observer.on_train_start(SimpleNamespace(is_global_zero=True), None)
                if side == "candidate":
                    self.assertEqual(observer.expected, [zip_index.CALL])
                    self.assertIs(observer.hook[0], source)
                else:
                    self.assertFalse(observer.expected)

            with (
                patch.dict(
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
                    OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
                ),
                patch.object(zip_index_rank, "import_module", return_value=source),
            ):
                path = run / "runner.yaml"
                pilot = SimpleNamespace(main=main)
                self.assertEqual(config(path), (attempt, side, 0))
                zip_index_rank.run(path, pilot, dispatch, worker)
                with (
                    patch.dict(os.environ, OF3_OBSERVE="wrong"),
                    self.assertRaises(ValueError),
                ):
                    zip_index_rank.run(path, pilot, dispatch, worker)
            self.assertIs(worker._config, config)
            self.assertIs(dispatch.DispatchCounts, Dispatch)
