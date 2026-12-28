"""Rehearse the installed seed-43 rank, launch postcheck and paired reader offline."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import check_audit
from scripts.openbind.profiling import rerun, stack_seed_pair_prepare
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import test_stack_seed_audit as fixture
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_adds_pair import arm, smoke
from scripts.openbind.profiling.test_stack_placement_reader import campaign
from scripts.openbind.profiling.test_stack_seed_evidence import calls

PARENT = fixture.JOBS[2]
JOBS = (PARENT + 1, PARENT + 2)
KEYS = ("candidate-adds-original", "candidate-adds-fused")
TOOLS = Path("scripts/openbind/profiling")


def seed_inputs(stage):
    """Replace only the trust anchors for synthetic inputs, never the validators."""
    (stage / "pilot").mkdir()
    (stage / "env").mkdir()
    (stage / "env/runtime-8399.sha256").write_text(
        f"{audit.RUNTIME}  runtime-8399.tar\n"
    )
    model = stage / audit.MODEL
    model.write_text("synthetic weights")
    (stage / "weights.sha256").write_text(f"{rerun.sha(model)}  {model.name}\n")
    subset = stage / "pilot/train_pdb_subset.yaml"
    subset.write_text("private subset")
    manifest = stage / "pilot.sha256"
    manifest.write_text(f"{rerun.sha(subset)}  pilot/{subset.name}\n")
    (stage / "pilot.verified").write_text(f"{rerun.sha(manifest)}  pilot.sha256\n")
    pins = dict(
        REFERENCES=fixture.audits(stage),
        PILOT=rerun.sha(manifest),
        WEIGHTS=rerun.sha(model),
        RECYCLE_STATE=audit._hash(fixture.STATE, canonical=True),
    )
    for old, new in zip(fixture.JOBS[:2], (9634, 9635), strict=True):
        (stage / f"audit-{old}").rename(stage / f"audit-{new}")
    parent = fixture.parent(stage)
    with patch.multiple(audit, **pins):
        receipt = audit.extract(stage, 9634, 9635, PARENT)
    return pins, parent, audit._hash(receipt, canonical=True)


def continuation(root, reference, parent, key, job, seconds):
    folder, run = arm(root, reference, key, job, seconds, loop=True)
    config = run / "runner.yaml"
    old = rerun.sha(config)
    config.write_text(
        config.read_text()
        .replace("seed: 42", "seed: 43")
        .replace(
            "parent-cueq-384-8051/checkpoints/last.ckpt",
            f"{parent.name}/checkpoints/epoch.ckpt",
        )
    )
    inputs = run / "inputs.sha256"
    inputs.write_text(
        inputs.read_text()
        .replace(old, rerun.sha(config))
        .replace("parent-cueq-384-8051", parent.name)
        .replace("a" * 64, audit._load(parent / "verified.json")["sha256"])
    )
    write(run / "dispatch.json", calls())
    draws, epochs = check_audit.load_audit(root.parents[1] / "audit-9635", 2)
    for rank, records in enumerate(draws):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        chunks = run / f"chunk-{rank:05d}.json"
        heights = audit._load(chunks)
        for row, chunk, expected in zip(
            rows[1:-2], heights, records[200:], strict=True
        ):
            (draw,) = row["microbatches"]
            draw.update({k: expected[k] for k in check_audit.FIELDS})
            draw["recycles"] = int(audit.SCHEDULE[row["step"] - 1])
            chunk["height"] = expected["height"]
        fixture.lines(path, rows)
        write(chunks, heights)
    write(run / "summary.json", audit.load_run(run)[0])
    write(
        folder / "audit.json",
        dict(
            audit="audit-9635",
            epochs=epochs,
            matches=[check_audit.compare(draws, run, 1)],
        ),
    )
    return folder, run


class SeedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.pins, cls.parent, digest = seed_inputs(stage)
        ref = cls.archive = stage / rerun.PHASE_PROBE_REFERENCE
        reference = campaign(ref.parents[2], 9310, 5)
        write(ref / "dispatch.json", calls(reference=True))
        (ref / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(ref / "summary.json", audit.load_run(ref)[0])
        cls.smoke = smoke(stage)
        root = cls.root = stage / "profiling/repeat-00000001"
        root.mkdir()
        stack_seed_pair_prepare.build(root, PARENT, digest)
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(f"candidate {k} {j}\n" for k, j in zip(KEYS, JOBS, strict=True))
        )
        cls.arms = [
            continuation(root, reference, cls.parent, key, job, seconds)
            for key, job, seconds in zip(KEYS, JOBS, (5, 4), strict=True)
        ]
        launcher = (root / "candidate/src" / TOOLS / "launch.sh").read_text()
        cls.postcheck = launcher.split("<<'RECEIVER'\n")[1].split("\nRECEIVER\n")[0]

    def private(self, code, *args, side="candidate", ok=True, **env):
        # The training and evaluator readers are imported from separate snapshots.
        # The subprocess has no path back to the working tree or scheduler.
        bootstrap = f"""
import sys, json
from pathlib import Path
from scripts.openbind.profiling import stack_seed_pair as pair
from scripts.openbind.profiling import stack_adds_pair_rank as worker
from scripts.openbind.profiling import receiver_pair
tools = Path("{side}/src/scripts/openbind/profiling").resolve()
for module in (pair, pair.evidence, pair.audit,
               pair.stack_placement, receiver_pair, worker):
    assert Path(module.__file__).resolve().parent == tools
for key, value in {self.pins!r}.items():
    setattr(pair.audit, key, value)
"""
        result = subprocess.run(
            [sys.executable, "-BS", "-", *map(str, args)],
            cwd=self.root,
            env=dict(PYTHONPATH=f"{side}/src", OF3_AUDIT_RANKS="8", **env),
            input=bootstrap + code,
            text=True,
            capture_output=True,
            timeout=45,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        if not ok:
            self.assertIn("ValueError", result.stderr)
            self.assertFalse(result.stdout)
        return result.stdout

    def extract(self, jobs=JOBS, **options):
        return self.private(
            "report = pair.extract(Path.cwd(), *map(int, sys.argv[1:]))\n"
            "print(json.dumps(report, allow_nan=False))",
            *jobs,
            **options,
        )

    def check_worker(self, index, *, ok=True, **overrides):
        key = KEYS[index]
        folder, run = self.arms[index]
        env = dict(
            PAIR_ROOT=str(self.root),
            STAGE=str(self.stage),
            ATTEMPT=str(folder),
            C=str(folder.parent),
            OF3_OBSERVE=str(self.root / "observations" / key),
            RUN_KEY=key,
            MODE="off",
            STOP="400",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="43",
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            SLURM_JOB_ID=str(JOBS[index]),
            RUNTIME="8399",
            PARENT=self.parent.name,
            TORCHINDUCTOR_COMPILE_THREADS="2",
        )
        roles = """
import os
for rank in range(8):
    os.environ.update(SLURM_PROCID=str(rank), SLURM_LOCALID=str(rank))
    assert worker.role(Path(sys.argv[1]) / "runner.yaml") == (
        Path(os.environ["ATTEMPT"]), rank,
        os.environ["RUN_KEY"].removeprefix("candidate-adds-"))
"""
        self.private(roles + self.postcheck, run, ok=ok, **(env | overrides))

    def test_pair(self):
        result = self.extract()
        for marker in ("private", "sha256", str(self.root), "example"):
            self.assertNotIn(marker, result)
        row = json.loads(result)
        self.assertEqual(row, json.loads(self.extract(side="baseline")))
        self.assertEqual(row["reference_job"], JOBS[0])
        self.assertEqual(row["parent_job"], PARENT)
        self.assertEqual(row["train_seed"], 43)
        self.assertEqual(row["dispatch_reference"], 9310)
        self.assertEqual(row["smoke_job"], 9513)
        self.assertEqual((row["audit384_job"], row["audit_job"]), (9634, 9635))
        self.assertIs(row["receiver_loop"], True)
        comparison = row["comparison"]
        self.assertEqual(comparison["matched_samples"], 1600)
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["speedup"], 1.25)
        for role, job in zip(("original", "fused"), JOBS, strict=True):
            self.assertEqual(row[role]["job"], job)
            self.assertEqual(row[role]["first_clip_calls"], 1)
            self.assertEqual(row[role]["coverage"][role], 76800)
            self.assertEqual(row[role]["receiver"]["timed"]["deliveries"], 1440)

    def test_installed_postcheck(self):
        for index in range(2):
            self.check_worker(index)
        for change in (dict(OF3_TRAIN_SEED="42"), dict(PARENT="parent-cueq-384-8051")):
            self.check_worker(0, ok=False, **change)
        folder, run = self.arms[1]
        for path, old, new in (
            (run / "dispatch.json", '"turbo_attention": 600', '"turbo_attention": 360'),
            (
                run / "dispatch.json",
                f'"{rerun.CLIP_CALL}": 1',
                f'"{rerun.CLIP_CALL}": 0',
            ),
            (run / "chunk-00007.json", '"height": 8779', '"height": 8778'),
            (run / "chunk-00002.json", '"graphs": 1', '"graphs": 2'),
            (folder / "rank-6/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (folder / "rank-7/adds-counts.json", '"recompute": 24', '"recompute": 23'),
            (run / "metrics/rank-00007.jsonl", '"recycles": 3', '"recycles": 1'),
        ):
            with self.subTest(file=path.name, old=old), replaced(path, old, new):
                self.check_worker(1, ok=False)

    def test_changed_evidence(self):
        self.extract(jobs=JOBS[::-1], ok=False)
        folder, run = self.arms[0]
        for path, old, new in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (
                self.root / "candidate/src" / TOOLS / "queue_thread.py",
                "import ",
                "# drift\nimport ",
            ),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (
                self.archive / "dispatch.json",
                '"turbo_attention": 360',
                '"turbo_attention": 600',
            ),
            (
                self.stage / "audit-9635/rank-00007.jsonl",
                '"height": 8779',
                '"height": 8778',
            ),
            (self.parent / "runner.yaml", "data_seed: 43", "data_seed: 42"),
            (run / "runtime-8399.sha256", audit.RUNTIME, "c" * 64),
            (run / "dispatch.json", '"turbo_trimul": 600', '"turbo_trimul": 360'),
            (folder / "audit.json", "audit-9635", "audit-8050"),
            (self.arms[1][0] / "node", "private", "other"),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.extract(ok=False)
