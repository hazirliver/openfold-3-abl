"""CPU replay of the fused-first ordered additions pair on two nodes."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair as pair
from scripts.openbind.profiling import adds16_pair_prepare as prepare
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_stack16_delivery as base
from scripts.openbind.profiling.test_adds16_pair_launch import prefix
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh
from scripts.openbind.profiling.test_stack_adds_pair_rank import example

JOBS = (9961, 9960)  # Logical order is original, fused.
MODES = ("original", "fused")
KEYS = tuple(f"candidate-scale-{mode}" for mode in MODES)


def arm(root, control, key, job):
    folder, run = base._arm(root, control, key, job)
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    mode = MODES[KEYS.index(key)]
    for rank in range(16):
        (replay / f"rank-{rank:05d}.pt").write_text(f"replay {rank}")
        out = folder / f"rank-{rank}"
        write(out / "receiver.json", record(rank, 200))
        write(out / "adds-counts.json", example(rank, mode))
    return folder, run


def paired(stage, name="repeat-00000001", jobs=JOBS):
    base.stage_fixture(stage)
    _, _, smoke = base.campaign_fixture(stage, base.ArchiveJob(9367))
    _, _, control = base.campaign_fixture(stage, base.ArchiveJob(9368), smoke)
    prefix(stage)
    root = stage / "profiling" / name
    root.mkdir()
    plan = prepare.adapt(root, fresh(root))
    dry = subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
    )
    if dry.returncode:
        raise AssertionError(dry.stderr)
    ledger = root / "submission/ids"
    order = list(zip(KEYS, jobs, strict=True))
    if ledger.read_text().splitlines() != [
        f"candidate {KEYS[1]} 100",
        f"candidate {KEYS[0]} 101",
    ]:
        raise AssertionError("Expected the fused job to run first")
    ledger.write_text("".join(f"candidate {k} {j}\n" for k, j in reversed(order)))
    return root, plan, [arm(root, control, k, j) for k, j in order]


# Keep the repeated corruption checks fast by skipping the 9953 recheck.
# The successful CLI read still validates the exact 9953 plan and all 80 proofs.
READER = """
import json, sys
from pathlib import Path
from unittest.mock import patch
from scripts.openbind.profiling import adds16_pair as pair, stack16_delivery as delivery

root = Path.cwd()
with patch.object(pair, "_reference", lambda root, plan: delivery._reference(root)):
    try:
        if sys.argv[1] == "worker":
            pair.check_attempt(root, Path(sys.argv[2]), sys.argv[3])
        else:
            data = pair.extract(root, *map(int, sys.argv[1:]))
            print(json.dumps(data, allow_nan=False))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(17)
"""


class Additions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.plan, cls.arms = paired(cls.stage)

    def staged(self, *args, reject=False):
        entry = ("-c", READER) if args or reject else ("-m", pair.__name__)
        result = subprocess.run(
            [sys.executable, "-BS", *entry, *map(str, args or JOBS)],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 17 if reject else 0, result.stderr)
        if reject or args[:1] == ("worker",):
            self.assertEqual(result.stdout, "")
            return None
        for marker in ("private", "example", str(self.stage), "sha256", "one,two"):
            self.assertNotIn(marker, result.stdout)
        return json.loads(result.stdout)

    def test_reader(self):
        row = self.staged()
        self.assertIs(row["trial_first"], True)
        self.assertIs(row["background_delivery"], True)
        self.assertEqual(row["additions_smoke_job"], 9953)
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 16)
        self.assertEqual(row["comparison"]["throughput_pct"], 0)
        self.assertEqual(row["matched_chunk_heights"], 3200)
        self.assertEqual(row["compiled_calls_per_arm"], 102400)
        for mode, job in zip(MODES, JOBS, strict=True):
            result = row[mode]
            self.assertEqual(result["job"], job)
            self.assertEqual(result["receiver"]["warmup"]["deliveries"], 320)
            self.assertEqual(result["receiver"]["timed"]["deliveries"], 2880)
            self.assertEqual(result["preclip"]["count"], 3200)
            self.assertEqual(result["power"]["updates"], 2880)
            expected = dict(
                ranks=16,
                updates=200,
                rank_updates=3200,
                forward=76800,
                recompute=76800,
                original=0,
                fused=0,
                strided=0,
                contiguous=0,
            )
            expected[mode] = 153600
            self.assertEqual(result["coverage"], expected)

    def test_plan_and_order(self):
        self.assertEqual(pair.KEYS, KEYS)
        self.assertEqual(self.plan["case"], "stack16-adds")
        self.assertEqual(
            self.plan["jobs"], [["candidate", k, "off"] for k in reversed(KEYS)]
        )
        self.assertEqual(
            self.plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL]
        )
        self.assertNotIn("receiver_loop", self.plan)
        first, second = (self.root / "submission/commands").read_text().splitlines()
        self.assertNotIn("afterok", first)
        self.assertIn("afterok:100", second)
        self.assertIn("--kill-on-invalid-dep=yes", second)
        for line, (attempt, _) in zip((second, first), self.arms, strict=True):
            self.assertIn(str(attempt), line)
            self.assertIn("-N2 -n16 --ntasks-per-node=8", line)
            self.assertIn("-t 01:15:00", line)
            self.assertIn("adds16_pair_rank.py", (attempt / "job").read_text())
        for delta in (
            dict(jobs=self.plan["jobs"][::-1]),
            dict(trial_first=1),
            dict(stack16_adds_pair=False),
            dict(additions_smoke_reference=base.pair.SMOKE),
            dict(expected_calls=[*self.plan["expected_calls"], rerun.CLIP_CALL]),
            dict(receiver_loop=True),
            dict(stack16_optimizer=True),
            dict(shared_prefetch=12),
            dict(stack16_smoke_reference=base.pair.CONTROL),
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | delta)
        self.staged(*reversed(JOBS), reject=True)
        self.staged(JOBS[0], 9953, reject=True)
        ledger = self.root / "submission/ids"
        entries = ledger.read_text().splitlines(keepends=True)
        with replaced(ledger, "".join(entries), "".join(reversed(entries))):
            self.staged(reject=True)

    def test_missing_or_invalid_smoke(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        previous = stage / pair.SMOKE
        root = previous.parent / "repeat-00000002"
        with self.assertRaises((ValueError, FileNotFoundError)):
            pair._reference(root, self.plan)
        previous.mkdir(parents=True)
        path = previous / "plan.json"
        write(path, {})
        with patch.object(pair.smoke, "compare_reference") as proof:
            with self.assertRaises(ValueError):
                pair._reference(root, self.plan)
            proof.assert_not_called()
            for matched, eligible in ((79, 80), (80, 79)):
                proof.return_value = dict(
                    matched_prefix_heights=matched, additions=dict(eligible=eligible)
                )
                with (
                    self.subTest(matched=matched, eligible=eligible),
                    patch.object(pair, "PLAN", rerun.sha(path)),
                    self.assertRaises(ValueError),
                ):
                    pair._reference(root, self.plan)
                proof.assert_called_with(previous, 9953)

    def test_staged_last_rank(self):
        attempt, run = self.arms[1]
        program = """
import os, sys
from pathlib import Path
from scripts.openbind.profiling import adds16_pair_rank as worker, adds16_callbacks

assert adds16_callbacks.adds_fast is worker.adds_fast
path = Path(sys.argv[1])
assert worker.role(path) == (Path(os.environ["ATTEMPT"]), 15, "fused")
os.environ["SLURM_NODEID"] = "0"
try:
    worker.role(path)
except ValueError:
    pass
else:
    raise AssertionError("Accepted rank 15 on the first node")
"""
        result = subprocess.run(
            [sys.executable, "-BS", "-c", program, run / "runner.yaml"],
            cwd=self.root,
            capture_output=True,
            text=True,
            env=dict(
                PYTHONPATH="candidate/src",
                PAIR_ROOT=str(self.root),
                C=str(self.root / "candidate"),
                ATTEMPT=str(attempt),
                RUN_KEY=KEYS[1],
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="2",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                OF3_AUDIT_RANKS="16",
                OF3_OBSERVE=str(self.root / "observations" / KEYS[1]),
                SLURM_NTASKS="16",
                SLURM_JOB_NUM_NODES="2",
                SLURM_JOB_ID=str(JOBS[1]),
                SLURM_LOCALID="7",
                SLURM_NODEID="1",
                SLURM_PROCID="15",
                RUNTIME="8399",
                PARENT="parent-native-384-8433",
                TORCHINDUCTOR_COMPILE_THREADS="2",
            ),
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_before_marker(self):
        (original, run), (fused, _) = self.arms
        markers = (original / "verified", fused / "verified")
        for marker in markers:
            marker.unlink()
        try:
            self.staged("worker", fused, KEYS[1])
            self.staged("worker", original, KEYS[0], reject=True)
            markers[1].touch()
            self.staged("worker", original, KEYS[0])
            self.staged("worker", original, KEYS[1], reject=True)
            self.staged(reject=True)
            replay = run / "replay/epoch-00002/rank-00015.pt"
            with replaced(replay, "replay 15", "replay 7"):
                self.staged("worker", original, KEYS[0], reject=True)
        finally:
            for marker in markers:
                marker.touch()

    def test_count_integrity(self):
        for mode, (folder, _) in zip(MODES, self.arms, strict=True):
            counts = folder / "rank-15/adds-counts.json"
            for before, after in (
                ('"step": 400', '"step": 399'),
                ('"rank": 15', '"rank": 7'),
                ('"recompute": 24', '"recompute": 23'),
                ('"contiguous": 0', '"contiguous": false'),
                ('"forward": 24', '"forward": 24, "forward": 24'),
            ):
                with (
                    self.subTest(mode=mode, before=before),
                    replaced(counts, before, after),
                    self.assertRaises(ValueError),
                ):
                    pair.coverage(folder, mode)

    def test_receipts(self):
        (first, original), (second, fused) = self.arms
        a = first / "rank-15/adds-counts.json"
        b = second / "rank-15/adds-counts.json"
        for path, old, new in (
            (a, '"original": 48', '"original": 47'),
            (b, '"fused": 48', '"fused": 0'),
            (first / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (second / "rank-15/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (second / "node", "one,two", "two,one"),
            (first / "tools/adds16_callbacks.py", "def role", "def other"),
            (second / "tools/stack16_delivery_rank.py", "def role", "def other"),
            (original / "dispatch.json", "{", f'{{"{rerun.CLIP_CALL}": 1,'),
            (fused / "replay/epoch-00002/rank-00015.pt", "replay 15", "replay 7"),
        ):
            with self.subTest(path=path, old=old), replaced(path, old, new):
                self.staged(reject=True)
