"""Exercise the disposable seed-43 worker on both logical roles, trial first."""

import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import index16_pair as original
from scripts.openbind.profiling import index16_seed_rank as seed
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_index16_pair_rank as fixture


def reader(helpers):
    module = SimpleNamespace(KEYS=original.KEYS, require=original.require, rerun=rerun)
    exec(seed.source(helpers), vars(module))
    return module


class SeedRank(unittest.TestCase):
    environment = fixture.IndexWorker.environment

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / original.ENTRY
        shutil.copyfile(rerun.HERE / original.ENTRY, self.path)

    def stage(self, n):
        digest = seed.adapt(self.root, n)
        self.assertEqual(digest, rerun.sha(self.path))
        pair = reader(n)
        for key in ("ENTRY", "TOOLS", "RANKS", "compare_runs", "side", "read"):
            setattr(pair, key, getattr(original, key))
        pair.check_files = Mock()
        pair.validate_plan = Mock()
        with patch.object(profiling, "index16_pair", pair):
            self.worker = fixture.load(self.path)
        self.assertEqual(self.worker.FIRST_CALLS, n)

    def test_protect_sources(self):
        for n in (None, True, False, 0, -2, 3, "4", 2.0):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    seed.source(n)
                with self.assertRaises(ValueError):
                    seed.adapt(self.root, n)
        self.assertEqual(rerun.sha(self.path), original.RANK)
        with self.assertRaises(ValueError):
            seed.adapt(rerun.HERE, 8)
        with self.path.open("a") as stream:
            stream.write("\n")
        with self.assertRaises(ValueError):
            seed.adapt(self.root, 8)

    def test_seed_and_parent(self):
        self.stage(6)
        (self.root / "plan.json").write_text("{}")
        for indexed in (True, False):
            with (
                self.environment(indexed, 15) as (folder, path),
                patch.dict(
                    os.environ, OF3_TRAIN_SEED="43", PARENT="parent-native-384-8529"
                ),
            ):
                folder.mkdir(parents=True)
                (folder / "run").write_text(str(path.parent))
                plan = folder.parent / "plan"
                plan.mkdir()
                (plan / original.KEYS[indexed]).write_text(str(folder))
                self.assertEqual(self.worker.role(path), (folder, 15, indexed))
                for bad in (
                    dict(OF3_TRAIN_SEED="42"),
                    dict(PARENT="parent-native-384-8433"),
                    dict(SLURM_NODEID="0"),
                    dict(OF3_AUDIT_RANKS="8"),
                ):
                    with patch.dict(os.environ, bad), self.assertRaises(ValueError):
                        self.worker.role(path)

    def test_receipts(self):
        for n in (2, 14, 24, 102):
            pair = reader(n)
            self.assertIs(type(pair.FIRST), int)
            self.assertEqual(pair.FIRST, n)
            for indexed in (True, False):
                key = pair.KEYS[indexed]
                shared = dict(
                    first_index_groups=n // 2,
                    first_index_splits=n,
                    first_index_completed=1,
                )
                calls = shared | {rerun.CHUNK_CALL: 32}
                if indexed:
                    calls.update({rerun.INDEX_CALL: n, pair.BATCH_CALL: n // 2})
                before = calls.copy()
                self.assertEqual(
                    pair.counts(calls, key),
                    dict(
                        shared,
                        first_index_calls=n if indexed else 0,
                        first_batch_checks=n // 2 if indexed else 0,
                    ),
                )
                self.assertEqual(calls, before)
                for other in (pair.KEYS[not indexed], "unknown"):
                    with self.assertRaises(ValueError):
                        pair.counts(calls, other)
                for name in (*shared, rerun.INDEX_CALL, pair.BATCH_CALL):
                    for bad in (True, 0, 1.0, None, 1001):
                        with self.assertRaises(ValueError):
                            pair.counts(calls | {name: bad}, key)

    def exercise(self, indexed, rank=0, *, groups=None, accepted=True, swapped=False):
        """Keep real dispatch wrapping, counters, file writing and teardown."""
        pair = self.worker.pair
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            dispatch = fixture.load(rerun.HERE.parent / "dispatch.py")
        source = SimpleNamespace(split_feats_by_id=int)
        if indexed:
            source._split_ordered_groups = int
        if indexed != swapped:
            source._checked_index_batch = lambda: accepted

        def outer(optimal_mol_permutation):
            for _ in optimal_mol_permutation:
                split = (
                    source._split_ordered_groups
                    if indexed
                    else source.split_feats_by_id
                )
                split()
                split()
                if indexed:
                    source._checked_index_batch()

        source.get_final_atom_permutation_index = outer
        initial = vars(source).copy()

        class Manager:
            pass

        trainer = SimpleNamespace(is_global_zero=rank == 0)
        model = SimpleNamespace(grad_manager=Manager())
        modules = {
            rerun.CLIP_CALL.split(":")[0]: SimpleNamespace(
                PerSampleGradManager=Manager
            ),
            rerun.INDEX_CALL.split(":")[0]: source,
        }

        def start(counter, trainer, pl_module):
            counter.compiled = counter.chunk_smoke = False
            counter.chunk_observer = object()
            if trainer.is_global_zero:
                counter.stack = ExitStack()
                counter.expected = [rerun.PREP_CALL, rerun.CHUNK_CALL]
                counter.counts.update({rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32})

        def receive(*args):
            counter = dispatch.DispatchCounts(self.root)
            try:
                counter.on_train_start(trainer, model)
                # Unrelated uses of the general splitter must not count.
                source.split_feats_by_id()
                source.get_final_atom_permutation_index(
                    optimal_mol_permutation=range(
                        pair.FIRST // 2 if groups is None else groups
                    )
                )
                counter.on_train_batch_end(trainer, model, None, None, 0)
                self.assertIsNone(counter.stack)
                self.assertEqual(vars(source), initial)
                source.get_final_atom_permutation_index(range(1))
                counter.on_train_batch_end(trainer, model, None, None, 1)
            except Exception as exc:
                counter.on_exception(trainer, model, exc)
                raise

        receipt = self.root / "dispatch.json"
        receipt.unlink(missing_ok=True)
        with (
            patch.object(self.worker, "role", return_value=(self.root, rank, indexed)),
            patch.object(self.worker, "import_module", side_effect=modules.__getitem__),
            patch.object(self.worker.receive_rank, "run", side_effect=receive),
            patch.object(dispatch.DispatchCounts, "on_train_start", start),
            patch("builtins.print"),
        ):
            try:
                self.worker.run(self.path, object(), object(), dispatch)
            finally:
                self.assertEqual(vars(source), initial)
        self.assertEqual(receipt.exists(), rank == 0)
        if rank == 0:
            calls = original.read(receipt)
            report = pair.counts(calls, pair.KEYS[indexed])
            self.assertEqual(report["first_index_splits"], pair.FIRST)

    def test_worker(self):
        self.stage(14)
        for indexed in (True, False):
            for rank in (0, 8, 15):
                self.exercise(indexed, rank)
                with self.assertRaisesRegex(ValueError, "indexing route"):
                    self.exercise(indexed, rank, swapped=True)
            for groups in (0, 6, 8):
                with self.assertRaisesRegex(ValueError, "workload"):
                    self.exercise(indexed, groups=groups)
        for accepted in (False, 1, None):
            with self.assertRaisesRegex(ValueError, "fallback"):
                self.exercise(True, accepted=accepted)
        self.worker.pair.FIRST = 20
        with self.assertRaisesRegex(ValueError, "indexing route"):
            self.exercise(True)
