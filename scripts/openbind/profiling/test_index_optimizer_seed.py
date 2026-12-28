"""Rehearse the seed-43 pair locally with the launcher's scheduler stub."""

import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_seed as trial
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_index16_pair_rank import load


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.plan = trial.build(cls.root)
        cls.ids = trial.rehearse(cls.root)
        cls.tools = cls.root / "candidate/src" / trial.seed.TOOLS
        cls.worker = load(cls.tools / trial.pair.original.ENTRY)

    def test_plan(self):
        self.assertEqual(
            self.ids,
            ["candidate candidate-batched 100", "baseline candidate-compiled 101"],
        )
        self.assertEqual(self.plan["jobs"], trial.ORDER)
        self.assertEqual(self.plan["train_seed"], 43)
        self.assertEqual(self.plan["parent_job"], 9662)
        self.assertEqual(
            (self.plan["audit384_job"], self.plan["audit_job"]), (9634, 9635)
        )
        self.assertEqual(self.plan["seed_receipt_sha256"], trial.DIGEST)
        self.assertEqual(self.plan["patch_sha256"], rerun.LOOP_SCREEN_PATCH)
        pins = self.plan["manifests"]
        self.assertEqual(pins["baseline/core"], trial.pair.index.live.CORE)
        self.assertEqual(pins["candidate/core"], trial.pair.smoke.CORE)
        self.assertEqual(pins["baseline/helpers"], pins["candidate/helpers"])
        self.assertEqual(self.plan["shared_prefetch"], 8)
        self.assertEqual(self.plan["stop"], 400)
        self.assertNotIn("receiver_loop", self.plan)
        self.assertEqual(self.plan["optimizer_smoke_job"], 10011)
        for side in trial.pair.original.SIDES:
            tools = self.root / side / "src" / trial.seed.TOOLS
            for file, guard in (
                ("queue_thread.py", "data.data_seed == 43"),
                ("queue_thread.py", "sampler.seed == 43"),
                (trial.pair.original.ENTRY, 'OF3_TRAIN_SEED="43"'),
                (trial.pair.original.ENTRY, trial.seed.PARENT),
                ("launch.sh", trial.seed.SHAPE + "43"),
            ):
                self.assertIn(guard, (tools / file).read_text())

    def test_private_guard(self):
        # Each private tree has its own rerun module with the batched index pins.
        source = """
from pathlib import Path
from scripts.openbind.profiling import stack_optimizer_pair as guard
plan = guard.graph.read(Path('plan.json'))
guard.validate_plan(plan)
if hasattr(guard, 'extract'):
    raise AssertionError('Unexpected seed-42 extractor')
for change in (
    dict(train_seed=42), dict(train_seed=43.0), dict(parent_job=8529),
    dict(audit_job=8050), dict(audit384_job=8502), dict(seed_receipt_sha256='c'*64),
    dict(receiver_sha256=guard.rerun.RECEIVER_SHA256), dict(jobs=plan['jobs'][::-1]),
    dict(optimizer_smoke_job=9968), dict(stop=399), dict(unknown_flag=True),
):
    try:
        guard.validate_plan(plan | change)
    except ValueError:
        continue
    raise AssertionError(change)
"""
        for side in trial.pair.original.SIDES:
            subprocess.run(
                [sys.executable, "-BS", "-c", source],
                cwd=self.root,
                env={"PYTHONPATH": side + "/src"},
                check=True,
            )

    def test_tamper(self):
        for path in (
            self.tools / "queue_thread.py",
            self.root / "baseline/src" / trial.seed.TOOLS / trial.pair.original.ENTRY,
            self.root / "run_pair.sh",
            self.root / "candidate.patch",
            self.root / "plan.json",
        ):
            with (
                self.subTest(file=path.name),
                replaced(path, "\n", "\n\n"),
                self.assertRaises(ValueError),
            ):
                trial.verify(self.root)

    def test_staging_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            linked = Path(tmp) / "linked"
            linked.symlink_to(self.root, target_is_directory=True)
            for root in (self.root, linked):
                with self.assertRaises(ValueError):
                    trial._base(root)

    def test_dry_only(self):
        for mode in ("submit", "check"):
            result = subprocess.run(
                [sys.executable, "-BS", "-m", trial.__name__, mode],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid choice", result.stderr)
        self.assertIn("[[ $action == dry ]]", (self.root / "run_pair.sh").read_text())
        self.assertIn(
            "$(type -t sbatch) == function", (self.tools / "launch.sh").read_text()
        )

    def test_ledger(self):
        for name, before, after in (
            ("commands", "--dependency=afterok:100", "--dependency=afterany:100"),
            ("commands", "--kill-on-invalid-dep=yes", "--kill-on-invalid-dep=no"),
            ("commands", "01:00:00", "02:00:00"),
            ("commands", "-N1", "-N2"),
            ("commands", "hbm3:8", "hbm3:4"),
            ("commands", "-w dry", "-w other"),
            ("commands", "-J", "--extra -J"),
            ("ids", "candidate-batched 100", "candidate-batched 101"),
            ("ids", "baseline candidate-compiled", "candidate candidate-compiled"),
        ):
            path = self.root / "submission" / name
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                trial._ledger(self.root)

    def test_bad_parent(self):
        load_source = trial.audit._load
        for name, changes in (
            ("stack-seed43-parent.json", dict(replay_ranks=16)),
            ("stack-seed43-audits.json", dict(audit768=9673)),
        ):

            def altered(path, filename=name, change=changes):
                row = load_source(path)
                return row | change if path.name == filename else row

            with (
                patch.object(trial.audit, "_load", altered),
                self.assertRaises(ValueError),
            ):
                trial.evidence()
        for obj, name, value in (
            (trial, "PANEL", "0" * 64),
            (trial.interaction, "qualifies", lambda *args: False),
            (trial.pair, "PROOF", "0" * 64),
        ):
            with patch.object(obj, name, value), self.assertRaises(ValueError):
                trial.evidence()

    def test_dispatch(self):
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            dispatch = load(rerun.HERE.parent / "dispatch.py")
        source = SimpleNamespace(
            _split_ordered_groups=int, _checked_index_batch=lambda: True
        )

        def outer(optimal_mol_permutation):
            for _ in optimal_mol_permutation:
                source._split_ordered_groups()
                source._split_ordered_groups()
                source._checked_index_batch()

        source.get_final_atom_permutation_index = outer
        for batched in (False, True):
            observer = dispatch.DispatchCounts(self.root)
            observer.expected = []
            with (
                ExitStack() as observer.stack,
                patch.object(self.worker, "import_module", return_value=source),
            ):
                self.worker._observe_index(observer, 0)
                source.get_final_atom_permutation_index(range(12))
                calls = dict(observer.counts)
            self.assertIs(source.get_final_atom_permutation_index, outer)
            if batched:
                calls[rerun.CLIP_CALL] = 1
            expected = dict(
                first_index_groups=12,
                first_index_completed=1,
                first_index_splits=24,
                first_index_calls=24,
                first_batch_checks=12,
            )
            self.assertEqual(self.worker.counts(calls, batched), expected)
            with self.assertRaises(ValueError):
                self.worker.counts(calls, not batched)
            for change in (
                dict(first_index_groups=4),
                dict(first_index_splits=23),
                dict(first_index_completed=True),
                {rerun.INDEX_CALL: 8, self.worker.BATCH_CALL: 4},
                {self.worker.BATCH_CALL: 11},
                {rerun.INDEX_CALL: 24.0},
                {rerun.CLIP_CALL: False},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.worker.counts(calls | change, batched)
