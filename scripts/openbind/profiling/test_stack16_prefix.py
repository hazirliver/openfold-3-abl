"""Exercise the staged 2×8 stack prefix with independent audit and schedule data."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_prefix import (
    chunk_rows,
    grad_rows,
    layout,
    metrics,
)

# Start with the staged modules and a fresh check_audit.RANKS. Only the private
# archive preflight is outside this test. Prefix comparisons still read both sets
# of metrics and the entire two-epoch CPU audit from disk.
PREFIX = """
import os, runpy
from pathlib import Path
from unittest.mock import patch
from scripts.openbind.profiling import stack16

with patch.object(stack16, "schedule", return_value=None) as schedule:
    runpy.run_module("scripts.openbind.profiling.prefix", run_name="__main__")
    schedule.assert_called_once_with(Path(os.environ["STAGE"]))
"""


def rank_metrics(rank, audit, reference, run):
    metrics(rank, audit, reference, run, turbo=True)
    name = f"rank-{rank:05d}.jsonl"
    draws = [json.loads(line) for line in (audit / name).read_text().splitlines()]
    for index, draw in enumerate(draws):
        draw["crop_sha256"] = f"{1000 * (rank + 1) + index:064x}"
    (audit / name).write_text("".join(json.dumps(row) + "\n" for row in draws))
    for directory, suffix, crop in ((reference, "", 384), (run, ".partial", 768)):
        path = directory / "metrics" / (name + suffix)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0].update(world_size=16)
        if directory == run:
            rows[0]["device_assignment"] = f"{rank + 16:064x}"
        for row in rows[1:]:
            if row["event"] != "update":
                continue
            draw = row["microbatches"][0]
            draw["recycles"] = (row["step"] + 1) % 4
            if crop == 384:
                draw.update(
                    tokens=384, valid_tokens=316, crop_sha256=f"{rank + 32:064x}"
                )
            else:
                draw["crop_sha256"] = draws[row["step"] - 1]["crop_sha256"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class Stack16Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.root = root = stage / "profiling" / "trial"
        root.mkdir(parents=True)
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            experiment="stack-compile",
            candidate_name="stack-compile",
            candidate="turbo",
            shared_prefetch=8,
            turbo_runtime=8399,
            crop=768,
            stack16=True,
        )
        plan.update(
            case="candidate-smoke",
            backend="turbo",
            nodes=2,
            per_node=8,
            train_seed=42,
            parent_job=8433,
            audit_job=8432,
            jobs=[["candidate", "candidate-smoke", "markers"]],
            first=203,
            last=203,
            stop=205,
        )
        for key in ("pairs", "arms", "seeds"):
            plan.pop(key, None)
        rerun.validate_stack16(plan)
        write(root / "plan.json", plan)
        cls.run_dir = run = root / "candidate/runs/compare-turbo-768-95001"
        cls.attempt = attempt = root / "candidate/turbo-768-markers.abcdefgh"
        cls.reference = reference = stage / rerun.GRAPH_REFERENCE
        cls.audit = audit = stage / "audit-8432"
        for path in (run / "metrics", reference / "metrics", audit, attempt):
            path.mkdir(parents=True)
        for folder in (reference, run):
            (folder / "runtime-8399.sha256").write_text("d" * 64)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={rank} workers=1 depth=8 persistent=False\n"
                for rank in range(16)
            )
        )
        write(
            run / "dispatch.json",
            {
                "_attention": 818,
                "turbo_attention": 360,
                "turbo_trimul": 360,
                "turbo_trimul_fallback": 16,
                "_cueq_triangle_attn": 16,
                "_combine_projections": 16,
                rerun.NORM_CALL: 492,
                rerun.GRAD_CALL: 468,
                rerun.PREP_CALL: 1,
                rerun.CHUNK_CALL: 32,
            },
        )
        for rank in range(16):
            rank_metrics(rank, audit, reference, run)
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            checks = grad_rows()
            for row in checks:
                row.update(rank=rank, crop=768)
                row["checked"]["input"] = row["requested"]["input"] = 156
                row["relative_l2"]["input"] = row["max_abs"]["input"] = 0.0
            write(out / "update-checks.json", checks)
            write(
                run / f"chunk-{rank:05d}.json",
                [dict(row, rank=rank) for row in chunk_rows(True)],
            )
        write(attempt / "rank-0/pair-layout.json", layout())
        cls.env = dict(
            PAIR_ROOT=str(root),
            STAGE=str(stage),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            OF3_NODES="2",
            OF3_PER_NODE="8",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="16",
            OF3_GRAPH_REFERENCE=rerun.GRAPH_REFERENCE,
            AUDIT_768=str(audit),
            RUNTIME="8399",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            PARENT="parent-native-384-8433",
            FIRST="202",
            LAST="204",
            DETAIL_RANK="0",
            STOP="205",
        )
        cls.metric = run / "metrics/rank-00015.jsonl.partial"
        cls.schedule = reference / "metrics/rank-00015.jsonl"

    def prefix(self, *, audit=None, reference=None, **extra):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                PREFIX,
                self.run_dir,
                audit or self.audit,
                reference or self.reference,
            ],
            cwd=self.root / "candidate/src",
            env=self.env | extra,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def rejected(self, **changes):
        result = self.prefix(**changes)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ValueError:", result.stderr, result.stderr)
        self.assertEqual(result.stdout, "")

    def mutations(self, cases):
        for path, before, after in cases:
            with (
                self.subTest(path=path.name, field=before),
                replaced(path, before, after),
            ):
                self.rejected()

    def test_all_eighty_draws(self):
        result = self.prefix()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout), dict(first=201, last=205, ranks=16, matched=80)
        )

    def test_schedule_and_ordered_draws(self):
        self.mutations(
            (
                (self.schedule, '"step": 205', '"step": 206'),
                (self.schedule, '"lr": 0.01', '"lr": 0.02'),
                (self.schedule, '"recycles": 2', '"recycles": 1'),
                (self.metric, '"batch_idx": 4', '"batch_idx": 3'),
                (self.metric, '"example"', '"changed"'),
                (self.metric, '["A"]', '["B"]'),
                (self.metric, '"tokens": 768', '"tokens": 384'),
                (self.metric, '"valid_tokens": 700', '"valid_tokens": 699'),
                (self.metric, f'"{16204:064x}"', f'"{16203:064x}"'),
                (self.metric, '"finite": true', '"finite": false'),
                (self.metric, '"grad_norm": 1.0', '"grad_norm": NaN'),
                (self.metric, '"loss": 2.0', '"loss": Infinity'),
            )
        )
        # Change only the final CPU draw of the prefix.
        path = self.audit / "rank-00015.jsonl"
        last = path.read_text().splitlines()[204]
        with replaced(path, last, last.replace("700", "699")):
            self.rejected()

    def test_stack_receipts(self):
        rank = self.attempt / "rank-15"
        gradients = rank / "update-checks.json"
        chunks = self.run_dir / "chunk-00015.json"
        dispatch = self.run_dir / "dispatch.json"
        self.mutations(
            (
                (rank / "prefix", "205", "204"),
                (self.attempt / "job.log", "rank=15 workers=1", "rank=15 workers=2"),
                (gradients, '"calls": 156', '"calls": 155'),
                (gradients, '"step": 205', '"step": 204'),
                (gradients, '"within_tolerance": true', '"within_tolerance": false'),
                (gradients, '"checked": {"input": 156', '"checked": {"input": 155'),
                (chunks, '"graphs": 1', '"graphs": 2'),
                (chunks, '"calls": 32', '"calls": 31'),
                (chunks, '"step": 205', '"step": 204'),
                (chunks, '"rng_equal": true', '"rng_equal": false'),
                (dispatch, "468", "467"),
                (dispatch, "492", "491"),
                (dispatch, "360", "359"),
                (dispatch, "32", "31"),
                (dispatch, f'"{rerun.PREP_CALL}": 1', f'"{rerun.PREP_CALL}": 2'),
                (self.attempt / "rank-0/pair-layout.json", "768", "384"),
            )
        )

    def test_incomplete_coverage(self):
        for path in (
            self.run_dir / "chunk-00015.json",
            self.attempt / "rank-15/update-checks.json",
            self.audit / "rank-00015.jsonl",
        ):
            with self.subTest(file=path.name):
                moved = path.rename(path.with_suffix(".missing"))
                try:
                    self.rejected()
                finally:
                    moved.rename(path)

    def test_identities_and_hardware(self):
        self.mutations(
            (
                (self.metric, '"H100"', '"A100"'),
                (self.metric, '"world_size": 16', '"world_size": 8'),
                (self.metric, f'"{31:064x}"', f'"{16:064x}"'),
                (self.metric, '"bf16-mixed"', '"32-true"'),
                (self.metric, '"turbo_backend": "turbo"', '"turbo_backend": null'),
                (
                    self.metric,
                    'cueq_triangle_kernels": false',
                    'cueq_triangle_kernels": true',
                ),
                (
                    self.schedule,
                    'cueq_triangle_kernels": true',
                    'cueq_triangle_kernels": false',
                ),
                (self.root / "plan.json", '"audit_job": 8432', '"audit_job": 8431'),
                (self.root / "candidate.patch", "diff --git", "diff --changed"),
            )
        )
        for change in (
            dict(PARENT="parent-cueq-384-8051"),
            dict(OF3_TRAIN_SEED="43"),
            dict(OF3_REPLAY="candidate-1"),
            dict(SLURM_NTASKS="8"),
            dict(SLURM_JOB_NUM_NODES="1"),
            dict(TORCHINDUCTOR_COMPILE_THREADS="4"),
        ):
            with self.subTest(change=change):
                self.rejected(**change)
        for key, directory in (("audit", self.audit), ("reference", self.reference)):
            alias = self.root / directory.name
            alias.symlink_to(directory, target_is_directory=True)
            with self.subTest(key=key):
                self.rejected(**{key: alias})
