"""Exercise the private two-node indexing comparison on CPU fixtures only."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_prepare as prepare
from scripts.openbind.profiling import index16_smoke, rerun
from scripts.openbind.profiling import test_stack16_delivery as base
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_smoke import fixture
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh
from scripts.openbind.summarize import load_run

JOBS = (9901, 9902)


class SmokeJob(int):
    """Use the archived campaign name even in an isolated synthetic stage."""

    def __format__(self, spec):
        return "84Xpdw2z" if spec == "08d" else super().__format__(spec)


def prefix(stage):
    root, attempt, run = fixture(stage, SmokeJob(9887))
    path = run / "dispatch.json"
    write(path, read(path) | {rerun.INDEX_CALL: 20})
    receipt = attempt / "rank-0/index-checks.json"
    rows = read(receipt)
    rows[0].update(
        helpers=20,
        reference_splits=20,
        groups=60,
        batch_calls=9,
        batch_tables=30,
        batch_groups=29,
    )
    write(receipt, rows)
    return root, attempt, run


def arm(root, control, key, job):
    """Attach matching measurements to the exact staged command for each role."""
    side = pair.side(key)
    attempt = pair.compare_runs.attempt(root, side, key)
    run = root / side / f"runs/compare-turbo-768-{job}"
    shutil.copytree(control, run)
    ref = pair.compare_runs.attempt(control.parents[2], "candidate", "candidate-scale")
    shutil.copy(ref / "job.log", attempt)
    for name, value in dict(id=job, run=run, node="one,two").items():
        (attempt / name).write_text(str(value))
    (attempt / "verified").touch()
    audit = read(ref / "audit.json")
    audit["matches"][0]["run"] = run.name
    write(attempt / "audit.json", audit)
    path = run / "runner.yaml"
    path.write_text(path.read_text().replace(str(control), str(run)))
    inputs = run / "inputs.sha256"
    inputs.write_text(
        inputs.read_text()
        .replace(str(control), str(run))
        .replace(rerun.sha(control / "runner.yaml"), rerun.sha(path))
    )
    if side == "candidate":
        calls = run / "dispatch.json"
        write(calls, read(calls) | {rerun.INDEX_CALL: 20})
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    for rank in pair.RANKS:
        (replay / f"rank-{rank:05d}.pt").write_text(f"replay {rank}")
        out = attempt / f"rank-{rank}"
        out.mkdir()
        handoff = record(rank, 200)
        write(out / "resource-check.json", handoff["resources"])
        write(out / "receiver.json", handoff)
        device = f"{600 + rank:064x}"
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[0]["device_assignment"] = device
        base.lines(path, rows)
        name = f"gpu-{rank:05d}.json"
        sensor = read(control.parents[2] / "observations/candidate-scale" / name)
        write(obs / name, dict(sensor, job=str(job), device=device))
    write(run / "summary.json", load_run(run)[0])
    return attempt, run


def paired(stage, name="repeat-00000001", jobs=JOBS):
    base.stage_fixture(stage)
    _, _, smoke = base.campaign_fixture(stage, base.ArchiveJob(9367))
    _, _, control = base.campaign_fixture(stage, base.ArchiveJob(9368), smoke)
    prefix(stage)
    root = stage / "profiling" / name
    root.mkdir()
    plan = prepare.adapt(root, fresh(root))
    proc = subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
    )
    if proc.returncode:
        raise AssertionError(proc.stderr)
    (root / "submission/ids").write_text(
        "".join(
            f"{pair.side(k)} {k} {j}\n" for k, j in zip(pair.KEYS, jobs, strict=True)
        )
    )
    arms = [arm(root, control, key, j) for key, j in zip(pair.KEYS, jobs, strict=True)]
    return root, plan, arms


class IndexPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.plan, cls.arms = paired(cls.stage)
        cls.prefix = cls.stage / cls.plan["index_smoke_reference"]

    def staged(self, key=None):
        cmd = [sys.executable, "-BS"]
        src = "candidate"
        source = None
        if key is not None:
            src = pair.side(key)
            attempt, _ = self.arms[pair.KEYS.index(key)]
            cmd += ["-m", pair.__name__, self.root, attempt, key]
        else:
            cmd += ["-", *map(str, JOBS)]
            source = self.root / src / "src" / pair.TOOLS / "index16_pair.py"
        return subprocess.run(
            cmd,
            cwd=self.root,
            text=True,
            capture_output=True,
            env=dict(PYTHONPATH=f"{src}/src"),
            input=source.read_text() if source else None,
        )

    def test_actual_worker_import(self):
        # Exercise the real private worker and its pair reader in each tree.
        for i, key in enumerate(pair.KEYS):
            folder, run = self.arms[i]
            rank = 15 if i else 0
            base = self.root / pair.side(key)
            env = dict(
                PAIR_ROOT=str(self.root),
                ATTEMPT=str(folder),
                RUN_KEY=key,
                C=str(base),
                OF3_OBSERVE=str(self.root / "observations" / key),
                SLURM_JOB_ID=str(JOBS[i]),
                SLURM_PROCID=str(rank),
                SLURM_NODEID=str(rank // 8),
                SLURM_LOCALID=str(rank % 8),
                SLURM_JOB_NUM_NODES="2",
                SLURM_NTASKS="16",
                STOP="400",
                MODE="off",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                RUNTIME="8399",
                PARENT="parent-native-384-8433",
                OF3_AUDIT_RANKS="16",
                OF3_NODES="2",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                PYTHONPATH=str(base / "src"),
            )
            program = (
                "from scripts.openbind.profiling.index16_pair_rank import role\n"
                "from pathlib import Path\nimport sys\n"
                "folder,rank,trial=role(Path(sys.argv[1]))\n"
                "assert rank==int(sys.argv[2]) and trial==bool(int(sys.argv[3]))"
            )
            cmd = [
                sys.executable,
                "-BS",
                "-c",
                program,
                str(run / "runner.yaml"),
                str(rank),
                str(i),
            ]
            good = subprocess.run(
                cmd, capture_output=True, text=True, cwd=self.root, env=env
            )
            self.assertEqual(good.returncode, 0, good.stderr)
            bad = subprocess.run(
                cmd,
                capture_output=True,
                cwd=self.root,
                env=env | {"RUN_KEY": pair.KEYS[1 - i]},
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_reader(self):
        self.assertEqual(pair.preflight(self.root, self.stage), self.plan)
        result = self.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        for private in ("private", str(self.stage), "example", "one,two", "sha256"):
            self.assertNotIn(private, result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual((row["smoke_job"], row["index_smoke_job"]), (9367, 9887))
        self.assertEqual(row["reference_job"], 9368)
        self.assertEqual(row["matched_prefix_heights"], 80)
        self.assertEqual(row["matched_chunk_heights"], 3200)
        self.assertEqual(row["compiled_calls_per_arm"], 102400)
        self.assertEqual(row["graphs_per_rank"], 1)
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 16)
        self.assertEqual(row["comparison"]["throughput_pct"], 0)
        self.assertFalse(row["same_reference_placement"])
        self.assertTrue(row["background_delivery"])
        for i, key in enumerate(("control", "indexed")):
            arm = row[key]
            self.assertEqual((arm["job"], arm["first_index_calls"]), (JOBS[i], i * 20))
            self.assertEqual(arm["receiver"]["warmup"]["deliveries"], 320)
            self.assertEqual(arm["receiver"]["timed"]["deliveries"], 2880)
            self.assertEqual(arm["preclip"]["count"], 3200)
            self.assertEqual(arm["power"]["updates_near"], 2880)

    def test_worker_postchecks(self):
        for key, (attempt, _) in zip(pair.KEYS, self.arms, strict=True):
            marker = attempt / "verified"
            marker.unlink()
            try:
                result = self.staged(key)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(result.stdout)
                self.assertNotEqual(self.staged().returncode, 0)
            finally:
                marker.touch()
            with self.assertRaises(ValueError):
                pair.check_attempt(
                    self.root, attempt, pair.KEYS[1 - pair.KEYS.index(key)]
                )

    def test_plan(self):
        rerun.validate_stack16(pair.normalized(self.plan))
        self.assertEqual(
            self.plan["changes"], {index16_smoke.TARGET: index16_smoke.CHANGE}
        )
        self.assertEqual(self.plan["case"], "stack16-index")
        self.assertIs(self.plan["stack16_index_pair"], True)
        self.assertEqual(self.plan["manifests"]["baseline/core"], rerun.PHASE_CORE)
        self.assertEqual(self.plan["manifests"]["candidate/core"], index16_smoke.CORE)
        for bad in (
            dict(stack16_index_pair=1),
            dict(stack16_optimizer=True),
            dict(changes=rerun.STACK_LOOP_CHANGES),
            dict(expected_calls=[*self.plan["expected_calls"], rerun.CLIP_CALL]),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(index_smoke_reference=pair.delivery.SMOKE),
            dict(index_smoke_reference="../escape"),
            dict(
                index_smoke_reference=self.plan["index_smoke_reference"].replace(
                    "9887", "9888"
                )
            ),
            dict(stack16_delivery=True),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(patch_sha256=rerun.STACK_LOOP_PATCH),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}
            ),
        ):
            with self.subTest(override=bad), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | bad)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *JOBS[::-1])
        with self.assertRaises(ValueError):
            pair.delivery.validate_plan(self.plan)

    def test_receipts(self):
        (first, a), (second, b) = self.arms
        count = f'"{rerun.INDEX_CALL}": 20'
        prefix = pair.compare_runs.attempt(
            self.prefix.parents[2], "candidate", "candidate-smoke"
        )
        for file, old, new in (
            (self.root / "submission/ids", "baseline", "candidate"),
            (a / "dispatch.json", "{", f'{{"{rerun.INDEX_CALL}": 0,'),
            (b / "dispatch.json", count, count[:-2] + "true"),
            (b / "dispatch.json", count, count[:-2] + "18"),
            (b / "dispatch.json", "{", f'{{"{rerun.CLIP_CALL}": 1,'),
            (self.prefix / "dispatch.json", rerun.INDEX_CALL, "other"),
            (prefix / "rank-15/index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            (first / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (second / "rank-15/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (second / "node", "one,two", "two,one"),
            (b / "replay/epoch-00002/rank-00015.pt", "replay 15", "replay 7"),
            (first / "tools" / pair.ENTRY, "def role", "def other"),
            (b / "chunk-00015.json", '"height": 1200', '"height": 1201'),
            (b / "chunk-00015.json", '"calls": 32', '"calls": 31'),
        ):
            with (
                self.subTest(file=file.name, field=old, value=new),
                replaced(file, old, new),
            ):
                result = self.staged()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)
