"""Synthetic private campaigns plus the anonymous 9452 ordered-index counts."""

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

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_index_pair as pair
from scripts.openbind.profiling import stack_index_pair_rank as worker
from scripts.openbind.profiling import test_receiver_pair as launch
from scripts.openbind.profiling.stack_index_pair_prepare import adapt
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import example
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign
from scripts.openbind.profiling.test_stack_prefix import chunk_rows, grad_rows, layout

JOBS = (9500, 9501)
COMMAND = [
    "--stack-index-pair" if arg == "--receiver-pair" else arg
    for arg in launch.ReceiverPairTest.command
]


def prepare(root):
    root.mkdir(parents=True)
    return rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="turbo",
        crop=768,
        candidate_name="stack-compile",
        experiment="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        stack_index_check=True,
    )


def smoke(stage, reference):
    run = stage / pair.SMOKE
    root = run.parents[2]
    prepare(root)
    base = root / "candidate"
    folder = base / "turbo-768-markers.job9452"
    folder.mkdir()
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("candidate candidate-smoke 9452\n")
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(folder))
    (folder / "run").write_text(str(run))
    (folder / "id").write_text("9452")
    (folder / "config").write_text("turbo 768 markers 202 204 205 0")
    (folder / "partial-verified").touch()
    shutil.copyfile(reference[0] / "job.log", folder / "job.log")
    proof = pair.read(
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/group-index-768-smoke.json"
    )
    write(
        folder / "prefix.json",
        dict(first=201, last=205, ranks=8, matched=40, index=proof["index"]),
    )
    (run / "metrics").mkdir(parents=True)
    calls = pair.read(reference[1] / "dispatch.json")
    write(run / "dispatch.json", calls | {rerun.INDEX_CALL: proof["first_calls"]})
    for rank in range(8):
        out = folder / f"rank-{rank}"
        out.mkdir()
        (out / "prefix").write_text("205")
        write(out / "index-checks.json", proof["per_rank"][rank])
        write(
            out / "update-checks.json",
            [dict(r, rank=rank, crop=768) for r in grad_rows()],
        )
        write(
            run / f"chunk-{rank:05d}.json",
            [
                dict(r, rank=rank, height=r["step"] * 10 + rank)
                for r in chunk_rows(True)
            ],
        )
        name = f"metrics/rank-{rank:05d}.jsonl"
        prefix = (reference[1] / name).read_text().splitlines(keepends=True)[:6]
        (run / (name + ".partial")).write_text("".join(prefix))
    write(folder / "rank-0/pair-layout.json", layout())
    return folder, run


def arm(root, ref, key, job, seconds):
    folder, run, obs = make_arm(root, ref, key, job, seconds)
    if key == pair.KEYS[0]:
        base = root / "baseline"
        old = run
        folder = folder.rename(base / folder.name)
        run = run.rename(base / "runs" / run.name)
        (root / "candidate/plan" / key).unlink()
        (base / "plan" / key).write_text(str(folder))
        (folder / "run").write_text(str(run))
        config = run / "runner.yaml"
        digest = rerun.sha(config)
        config.write_text(config.read_text().replace(str(old), str(run)))
        inputs = run / "inputs.sha256"
        inputs.write_text(
            inputs.read_text()
            .replace(str(old), str(run))
            .replace(digest, rerun.sha(config))
        )
    else:
        path = run / "dispatch.json"
        write(path, pair.read(path) | {rerun.INDEX_CALL: 8})
        path = run / "metrics/rank-00001.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        row = rows[30]
        row["grad_norm"] = row["microbatches"][0]["grad_norm"] = 20.0
        row["loss"] = row["microbatches"][0]["components"]["loss"] = 2.0
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    for rank in range(8):
        out = folder / f"rank-{rank}"
        write(
            out / "receiver.json",
            dict(
                rank=rank,
                resources=pair.read(out / "resource-check.json"),
                deliveries=example(200),
            ),
        )
        (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
    write(run / "summary.json", compare_runs.load_run(run)[0])
    return folder, run, obs


class StackIndexPairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        cls.smoke = smoke(stage, cls.ref)
        root = cls.root = stage / "profiling/private"
        cls.plan = adapt(root, prepare(root))
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        cls.dry = [compare_runs.attempt(root, pair.side(k), k) for k in pair.KEYS]
        cls.control, cls.indexed = (
            arm(root, cls.ref, k, j, t)
            for k, j, t in zip(pair.KEYS, JOBS, (5, 4), strict=True)
        )
        (root / "submission/ids").write_text(
            "baseline candidate-control 9500\ncandidate candidate-index 9501\n"
        )
        cls.env = dict(
            PATH=os.environ["PATH"],
            PYTHONPATH="candidate/src",
            PYTHONDONTWRITEBYTECODE="1",
            STAGE=str(stage),
            PAIR_ROOT=str(root),
            PARENT=parent.name,
            AUDIT_768="audit-8050",
            RUNTIME="8399",
            OF3_PROBE_REFERENCE=rerun.PHASE_PROBE_REFERENCE,
        )

    def test_dry(self):
        result = subprocess.run(COMMAND, check=True, capture_output=True, text=True)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        pair.validate_plan(plan)
        self.assertEqual(plan["jobs"], pair.fields()["jobs"])
        self.assertEqual(plan["changes"], {pair.SOURCE: rerun.INDEX_FILES})
        self.assertNotIn("stack_index_check", plan)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        for attempt in self.dry:
            script = (attempt / "job").read_text()
            self.assertIn(
                "exec python scripts/openbind/profiling/stack_index_pair_rank.py",
                script,
            )
            self.assertIn(
                "python -m scripts.openbind.profiling.stack_index_pair", script
            )
            self.assertNotIn("trace_rank.py", script)
        for extra in (["--stack-index-check"], ["--receiver-pair"], ["--nodes", "2"]):
            with self.subTest(extra=extra):
                trial = subprocess.run([*COMMAND, *extra], capture_output=True)
                self.assertNotEqual(trial.returncode, 0)

    def test_reader(self):
        result = pair.extract(self.root, *JOBS)
        self.assertEqual(result["smoke_job"], 9452)
        comparison = result["comparison"]
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["speedup"], 1.25)
        self.assertEqual(comparison["max_abs_mean_loss_delta"], 0.125)
        self.assertEqual(comparison["max_abs_rank_preclip_delta"], 19)
        self.assertEqual(comparison["worst_step"], 230)
        for i, role in enumerate(("control", "indexed")):
            self.assertEqual(result[role]["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(result[role]["first_index_calls"], 8 * i)
        text = json.dumps(result)
        for private in (
            "private",
            "rank-",
            "device_assignment",
            str(self.root),
            "replay/",
        ):
            self.assertNotIn(private, text)

    def test_staged(self):
        code = (
            (self.root / "run_pair.sh")
            .read_text()
            .split("<<'PY' > submission/queue\n")[1]
            .split("\nPY\n")[0]
        )
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-"],
            input=code,
            env=self.env,
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for key, (attempt, run, _) in zip(
            pair.KEYS, (self.control, self.indexed), strict=True
        ):
            verified = attempt / "verified"
            verified.unlink()
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-S",
                        "-m",
                        pair.__name__,
                        str(run),
                        str(attempt),
                        key,
                    ],
                    cwd=self.root,
                    env=self.env | {"PYTHONPATH": f"{pair.side(key)}/src"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            finally:
                verified.touch()
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-", *map(str, JOBS)],
            cwd=self.root,
            env=self.env,
            text=True,
            input=Path(pair.__file__).read_text(),
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["comparison"]["seconds_saved_per_update"], 1
        )

    def test_reject_plan_and_sources(self):
        for change in (
            dict(jobs=list(reversed(self.plan["jobs"]))),
            dict(stack_index_reference=rerun.PHASE_PROBE_REFERENCE),
            dict(receiver_loop=False),
            dict(stop=205),
            dict(crop=384),
            dict(phase_probe_reference=pair.SMOKE),
            dict(stack_index_check=True),
            dict(stack_index_rank_sha256="0" * 64),
            dict(expected_calls=self.plan["expected_calls"] + [rerun.INDEX_CALL]),
            dict(
                manifests=self.plan["manifests"]
                | {"baseline/core": rerun.STACK_CONTROL_CORE}
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        with self.assertRaises(ValueError):
            adapt(self.root, self.plan)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *reversed(JOBS))
        with (
            replaced(self.root / "candidate.patch", "diff --git", "changed"),
            self.assertRaises(ValueError),
        ):
            pair.stage(self.root, self.plan)
        with (
            replaced(self.root / "baseline/src" / pair.LOSS, "def ", "def BAD"),
            self.assertRaises(ValueError),
        ):
            pair.stage(self.root, self.plan)

    def test_reject_9452(self):
        folder, run = self.smoke
        # Preserve all counts while altering the rank-local proof.
        path = folder / "rank-0/index-checks.json"
        before = pair.read(path)
        changed = [dict(row) for row in before]
        changed[0]["indices"] += 1
        changed[1]["indices"] -= 1
        write(path, changed)
        try:
            with self.assertRaisesRegex(ValueError, "Changed 9452 proof"):
                pair.references(self.stage)
        finally:
            write(path, before)
        for path, old, new in (
            (folder / "rank-4/update-checks.json", '"finite": true', '"finite": false'),
            (run / "chunk-00002.json", '"height": 2012', '"height": 2013'),
            (run / "metrics/rank-00001.jsonl.partial", '"lr": 0.01', '"lr": 0.02'),
            (folder / "prefix.json", '"matched": 40', '"matched": 39'),
        ):
            with (
                self.subTest(path=path),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                pair.references(self.stage)

    def test_reject_timing(self):
        path = self.indexed[1] / "dispatch.json"
        calls = pair.read(path)
        try:
            for name, value in (
                (rerun.INDEX_CALL, 8.0),
                (rerun.INDEX_CALL, 4),
                (rerun.CLIP_CALL, 1),
                (rerun.GRAD_CALL, 469),
            ):
                write(path, calls | {name: value})
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pair._dispatch(self.plan, pair.KEYS[1], self.indexed[1])
            write(path, calls)
            with self.assertRaises(ValueError):
                pair._dispatch(self.plan, pair.KEYS[0], self.indexed[1])
        finally:
            write(path, calls)
        for bad in (
            (
                self.indexed[1] / "replay/epoch-00002/rank-00007.pt",
                "state-7",
                "state-0",
            ),
            (self.control[0] / "rank-4/receiver.json", '"rank": 4', '"rank": 5'),
            (self.indexed[0] / "node", "private", "other"),
            (self.indexed[1] / "chunk-00007.json", '"height": 4007', '"height": 4006'),
            (
                self.control[1] / "verified.json",
                '"adam_slots": 4147',
                '"adam_slots": 4096',
            ),
            (self.indexed[2] / "gpu-00005.json", '"job": "9501"', '"job": "9500"'),
        ):
            with (
                self.subTest(path=bad[0]),
                replaced(*bad),
                self.assertRaises(ValueError),
            ):
                pair.extract(self.root, *JOBS)
        extra = self.control[0] / "rank-1/index-checks.json"
        extra.touch()
        try:
            with self.assertRaises(ValueError):
                pair.extract(self.root, *JOBS)
        finally:
            extra.unlink()

    def test_worker(self):
        class Counts:
            def on_train_start(self, trainer, module):
                self.chunk_observer = object()
                self.chunk_smoke = self.compiled = False
                self.expected = []
                self.hooks = []

            def _instrument(self, source, name, call):
                self.hooks.append(call)

        dispatch = SimpleNamespace(DispatchCounts=Counts)
        name = rerun.INDEX_CALL.split(":")[1]
        for indexed, job, key, (attempt, run, _) in zip(
            (False, True), JOBS, pair.KEYS, (self.control, self.indexed), strict=True
        ):
            base = attempt.parent
            entry = base / "src/scripts/openbind/profiling/stack_index_pair_rank.py"
            source = SimpleNamespace(**({name: object()} if indexed else {}))
            path = run / "runner.yaml"
            for rank in (0, 7):
                env = self.env | dict(
                    MODE="off",
                    STOP="400",
                    C=str(base),
                    OF3_NODES="1",
                    ARM="turbo",
                    OF3_TRIANGLE_BACKEND="turbo",
                    RUN_KEY=key,
                    OF3_PER_NODE="8",
                    OF3_TRAIN_SEED="42",
                    OF3_AUDIT_RANKS="8",
                    OF3_OBSERVE=str(self.root / "observations" / key),
                    TORCHINDUCTOR_COMPILE_THREADS="2",
                    ATTEMPT=str(attempt),
                    SLURM_NTASKS="8",
                    SLURM_JOB_NUM_NODES="1",
                    SLURM_LOCALID=str(rank),
                    SLURM_PROCID=str(rank),
                    SLURM_JOB_ID=str(job),
                )

                def receive(
                    *args, path=path, rank=rank, attempt=attempt, indexed=indexed
                ):
                    self.assertEqual(
                        args[:4],
                        (path, rank, "candidate-receive", attempt / f"rank-{rank}"),
                    )
                    counts = dispatch.DispatchCounts()
                    counts.on_train_start(
                        SimpleNamespace(is_global_zero=rank == 0), None
                    )
                    self.assertEqual(
                        counts.expected,
                        [rerun.INDEX_CALL] if indexed and rank == 0 else [],
                    )
                    self.assertEqual(counts.hooks, counts.expected)

                with (
                    patch.dict(os.environ, env, clear=True),
                    patch.object(worker, "__file__", str(entry)),
                    patch.object(
                        worker.receive_rank, "run", side_effect=receive
                    ) as call,
                    patch.object(worker, "import_module", return_value=source),
                ):
                    worker.run(path, None, None, dispatch)
                    call.assert_called_once()
                    with (
                        patch.dict(os.environ, MODE="markers"),
                        self.assertRaises(ValueError),
                    ):
                        worker.run(path, None, None, dispatch)
                    with (
                        patch.object(
                            worker,
                            "import_module",
                            return_value=SimpleNamespace(
                                **({} if indexed else {name: object()})
                            ),
                        ),
                        self.assertRaises(ValueError),
                    ):
                        worker.run(path, None, None, dispatch)
                    self.assertIs(dispatch.DispatchCounts, Counts)


if __name__ == "__main__":
    unittest.main()
