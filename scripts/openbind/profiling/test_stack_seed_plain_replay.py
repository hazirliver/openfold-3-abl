"""Replay both seed-43 ordered-addition arms with the standard optimizer."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_seed_plain as trial
from scripts.openbind.profiling import test_stack_seed_pair_prepare as scheduler
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_batch_seed_replay import _inputs
from scripts.openbind.profiling.test_stack_adds_pair import arm
from scripts.openbind.profiling.test_stack_seed_audit import parent as make_parent

PARENT = 9662


def parent(stage):
    """Bind the synthetic checkpoint to 9662 before creating its audit receipt."""
    old = make_parent(stage)
    run = old.rename(old.with_name(f"parent-cueq-384-{PARENT}"))
    config = run / "runner.yaml"
    digest = rerun.sha(config)
    config.write_text(config.read_text().replace(str(old), str(run)))
    inputs = run / "inputs.sha256"
    inputs.write_text(
        inputs.read_text()
        .replace(str(old), str(run))
        .replace(digest, rerun.sha(config))
    )
    write(run / "summary.json", compare_runs.load_run(run)[0])
    return run


def standard(*args, loop):
    # The shared continuation fixture defaults to a batched optimizer.
    return arm(*args, loop=False)


class LocalTransport(unittest.TestCase):
    def test_submit(self):
        # The private fixture PATH contains only local stubs for SSH and Slurm.
        class Fixture(scheduler.Prepare):
            pass

        self.addCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        mock = Fixture.mock
        root = mock.root / "timing"
        root.mkdir()
        digest = replay.audit._hash(replay.audit._load(Fixture.receipt), canonical=True)
        trial._stage(root, replay.PARENT, digest)
        with (
            patch.multiple(trial.shared, PARENT=replay.PARENT, DIGEST=digest),
            patch.object(trial, "SNAPSHOT", trial.quality.snapshot(root)),
        ):
            script = trial.launcher()

        def invoke(action, **env):
            return subprocess.run(
                [
                    "bash",
                    "-c",
                    script,
                    str(scheduler.SCRIPT),
                    action,
                    scheduler.WORKER,
                    root,
                ],
                cwd=mock.root,
                env=mock.env | env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )

        checked = invoke("check")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("Verified seed-43 parent", checked.stdout)
        reserved = invoke("submit", LATE_PENDING="worker-[9-10]")
        self.assertNotEqual(reserved.returncode, 0)
        self.assertIn("during placement", reserved.stderr)
        self.assertFalse(mock.submissions.exists())
        result = invoke("submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        original, fused = mock.submissions.read_text().splitlines()
        self.assertNotIn("--dependency", original)
        self.assertIn("--dependency=afterok:9800 --kill-on-invalid-dep=yes", fused)
        for key, line in zip(replay.KEYS, (original, fused), strict=True):
            self.assertEqual(line.split()[0], key)
            self.assertIn("-N1 -n8 --ntasks-per-node=8", line)
            self.assertIn("-t 01:00:00 -w worker-10", line)


class PlainReplay(unittest.TestCase):
    private = replay.SeedReplay.private
    extract = replay.SeedReplay.extract
    check_worker = replay.SeedReplay.check_worker

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        with (
            patch.object(replay.fixture, "parent", parent),
            patch.object(replay, "PARENT", PARENT),
        ):
            cls.pins, cls.parent, digest = _inputs(stage, None)
        ref = cls.archive = stage / rerun.PHASE_PROBE_REFERENCE
        reference = replay.campaign(ref.parents[2], 9310, 5)
        # The generic timing fixture uses a different learning rate.
        for path in [ref / "verified.json", *(ref / "metrics").glob("rank-*.jsonl")]:
            path.write_text(path.read_text().replace('"lr": 0.01', '"lr": 0.0003'))
        write(ref / "dispatch.json", replay.calls(reference=True))
        shutil.copy(stage / "env/runtime-8399.sha256", ref)
        write(ref / "summary.json", compare_runs.load_run(ref)[0])
        cls.smoke = replay.smoke(stage)
        root = cls.root = stage / "profiling/repeat-00000001"
        root.mkdir()
        cls.plan = trial._stage(root, PARENT, digest)
        dry = subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=root,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=45,
        )
        if dry.returncode:
            raise AssertionError(dry.stderr)
        ledger = root / "submission/ids"
        cls.order = ledger.read_text().splitlines()
        ledger.write_text(
            "".join(
                f"candidate {key} {job}\n"
                for key, job in zip(replay.KEYS, replay.JOBS, strict=True)
            )
        )
        calls = replay.calls()
        del calls[rerun.CLIP_CALL]
        cls.arms = []
        with (
            patch.object(replay, "arm", standard),
            patch.object(replay, "calls", return_value=calls),
        ):
            for key, job, seconds in zip(replay.KEYS, replay.JOBS, (5, 4), strict=True):
                dry = compare_runs.attempt(root, "candidate", key)
                folder, run = replay.continuation(
                    root, reference, cls.parent, key, job, seconds
                )
                shutil.copyfile(dry / "job", folder / "job")
                shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
                cls.arms.append((folder, run))
        launch = root / "candidate/src" / replay.TOOLS / "launch.sh"
        cls.postcheck = (
            launch.read_text().split("<<'RECEIVER'\n")[1].split("\nRECEIVER\n")[0]
        )

    def test_reader(self):
        # Run the private module's CLI with only the synthetic CPU input pins.
        result = self.private(
            "import runpy\nrunpy.run_module(pair.__name__, run_name='__main__')",
            *replay.JOBS,
        )
        for field in ("private", str(self.stage), "sha256", "receiver_loop"):
            self.assertNotIn(field, result)
        row = json.loads(result)
        self.assertEqual(row, json.loads(self.extract(side="baseline")))
        trial.validate(row, *replay.JOBS)
        for key, value in dict(
            train_seed=43,
            parent_job=PARENT,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=replay.JOBS[0],
            smoke_job=9513,
        ).items():
            self.assertEqual(row[key], value, key)
        comparison = row["comparison"]
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["speedup"], 1.25)
        for name, job in zip(("original", "fused"), replay.JOBS, strict=True):
            entry = row[name]
            self.assertEqual(entry["job"], job)
            self.assertEqual(entry["timed_valid_tokens"], 820614)
            self.assertEqual(entry["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(entry["coverage"][name], 76800)
            self.assertIs(type(entry["first_clip_calls"]), int)
            self.assertEqual(entry["first_clip_calls"], 0)
        for target, changes in (
            (row, dict(receiver_loop=True)),
            (row, dict(dispatch_reference=9513)),
            (row, dict(train_seed=42)),
            (row["original"], dict(first_clip_calls=1)),
            (row["fused"], dict(first_clip_calls=False)),
            (comparison, dict(matched_replay_ranks=7)),
            (row["fused"]["coverage"], dict(fused=76799)),
        ):
            with (
                self.subTest(fields=list(changes)),
                patch.dict(target, changes),
                self.assertRaises(ValueError),
            ):
                trial.validate(row, *replay.JOBS)

    def test_rank_and_postcheck(self):
        self.assertNotIn("receiver_loop", self.plan)
        self.assertEqual(
            self.plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL]
        )
        self.assertEqual(
            self.order, [f"candidate {k} {i}" for i, k in enumerate(replay.KEYS, 100)]
        )
        for i in range(2):
            self.check_worker(i)
        for env in (
            dict(OF3_TRAIN_SEED="42"),
            dict(PARENT="parent-cueq-384-8051"),
            dict(RUN_KEY=replay.KEYS[1]),
            dict(SLURM_NTASKS="16"),
            dict(OF3_REPLAY="1"),
        ):
            with self.subTest(env=env):
                self.check_worker(0, ok=False, **env)
        attempt, run = self.arms[1]
        for path, old, new in (
            (run / "chunk-00007.json", '"height": 8779', '"height": 8778'),
            (attempt / "rank-7/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (attempt / "rank-7/adds-counts.json", '"recompute": 24', '"recompute": 23'),
            (run / "dispatch.json", '"turbo_attention": 600', '"turbo_attention": 360'),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.check_worker(1, ok=False)

    def test_optimizer_dispatch(self):
        for i, (_, run) in enumerate(self.arms):
            path = run / "dispatch.json"
            self.assertNotIn(rerun.CLIP_CALL, json.loads(path.read_bytes()))
            for value in ("0", "1"):
                with (
                    self.subTest(arm=i, value=value),
                    replaced(path, "{", f'{{"{rerun.CLIP_CALL}": {value}, '),
                ):
                    self.check_worker(i, ok=False)
                    self.extract(ok=False)

    def test_reject_replay_drift(self):
        self.extract(jobs=replay.JOBS[::-1], ok=False)
        folder, run = self.arms[1]
        for path, old, new in (
            (self.root / "plan.json", "{", '{"receiver_loop": true, '),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (
                self.archive / "dispatch.json",
                '"turbo_trimul": 360',
                '"turbo_trimul": 600',
            ),
            (
                self.stage / "audit-9635/rank-00007.jsonl",
                '"height": 8779',
                '"height": 8778',
            ),
            (folder / "node", "private", "other"),
            (folder / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.extract(ok=False)
