"""Exercise the real staged dispatch counter with a synthetic 2×8 worker."""

import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import compile_chunk, rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh

KEYS = ("candidate-scale-control", "candidate-scale-indexed")
SIDES = ("baseline", "candidate")


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IndexWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = cls.root = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        plan = fresh(root)
        (root / "plan.json").write_text(json.dumps(plan))
        # Supply the two timing roles separately from the private launch adapter.
        pair = SimpleNamespace(
            KEYS=KEYS,
            RANKS=delivery.RANKS,
            TOOLS="scripts/openbind/profiling",
            ENTRY="index16_pair_rank.py",
            rerun=rerun,
            read=delivery.read,
            require=delivery.require,
            compare_runs=delivery.compare_runs,
            check_files=delivery.check_files,
            validate_plan=delivery.validate_plan,
            side=lambda key: SIDES[KEYS.index(key)],
        )
        with patch.object(profiling, "index16_pair", pair, create=True):
            cls.worker = load(rerun.HERE / pair.ENTRY)
        for side, key in zip(SIDES, KEYS, strict=True):
            base = root / side
            folder = base / "turbo-768-off.test"
            folder.mkdir()
            (base / "plan").mkdir()
            (base / "plan" / key).write_text(str(folder))
            run = base / "runs/compare-turbo-768-9901"
            run.mkdir()
            (run / "runner.yaml").touch()
            (folder / "run").write_text(str(run))
            path = base / "src/scripts/openbind/dispatch.py"
            assert rerun.sha(path) == rerun.STACK_HOOKS
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            cls.dispatch = load(path)

    @contextmanager
    def environment(self, indexed, rank):
        key = KEYS[indexed]
        base = self.root / SIDES[indexed]
        folder = base / "turbo-768-off.test"
        tools = base / "src" / self.worker.pair.TOOLS
        env = dict(
            PAIR_ROOT=str(self.root),
            RUN_KEY=key,
            ATTEMPT=str(folder),
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            MODE="off",
            STOP="400",
            OF3_NODES="2",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_JOB_ID="9901",
            SLURM_LOCALID=str(rank % 8),
            SLURM_NODEID=str(rank // 8),
            SLURM_PROCID=str(rank),
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            C=str(base),
            OF3_OBSERVE=str(self.root / "observations" / key),
        )
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(self.worker, "__file__", tools / self.worker.pair.ENTRY),
            patch.object(
                self.worker.queue_thread, "__file__", tools / "queue_thread.py"
            ),
            patch.object(
                self.worker.receive_rank, "__file__", tools / "receive_rank.py"
            ),
        ):
            yield folder, base / "runs/compare-turbo-768-9901/runner.yaml"

    def test_placement(self):
        for indexed in (False, True):
            with self.environment(indexed, 15) as (folder, path):
                self.assertEqual(self.worker.role(path), (folder, 15, indexed))
                for bad in (
                    dict(SLURM_LOCALID="15"),
                    dict(SLURM_NODEID="0"),
                    dict(SLURM_JOB_ID="9902"),
                    dict(OF3_AUDIT_RANKS="8"),
                    dict(OF3_REPLAY="1"),
                    dict(OF3_TRAIN_SEED="43"),
                    dict(RUN_KEY=KEYS[not indexed]),
                    dict(MODE="markers"),
                ):
                    with (
                        self.subTest(bad=bad),
                        patch.dict(os.environ, bad),
                        self.assertRaises(ValueError),
                    ):
                        self.worker.role(path)

    def exercise(self, indexed, rank, *, count=20, swapped=False, optimizer=False):
        class Manager:
            pass

        if optimizer:
            Manager._foreach_rescale = int
        trainer = SimpleNamespace(global_rank=rank, is_global_zero=not rank)
        model = SimpleNamespace(grad_manager=Manager())
        layer = SimpleNamespace(forward=object())
        loss = SimpleNamespace(_prepare_lddt_reuse=int, _compiled_lddt_chunk=int)
        source = SimpleNamespace()
        if indexed != swapped:
            source._split_ordered_groups = int
        multiply = "openfold3.core.model.layers.triangular_multiplicative_update"
        norm = SimpleNamespace(_fused=int, _grad=int)
        modules = {
            "openfold3.core.model.layers.triangular_attention": SimpleNamespace(
                TriangleAttention=layer
            ),
            multiply: SimpleNamespace(
                TriangleMultiplicativeUpdate=layer,
                _cueq_triangle_mult=int,
                BaseTriangleMultiplicativeUpdate=SimpleNamespace(
                    _combine_projections=int
                ),
            ),
            "openfold3.core.model.primitives.attention": SimpleNamespace(
                _attention=int, _cueq_triangle_attn=int, _triton_evo_attn=int
            ),
            "openfold3.core.model.latent.base_blocks": SimpleNamespace(
                _PairLayerNorm=norm
            ),
            "openfold3.core.loss.diffusion": loss,
            "openfold3.core.utils.grad_manager": SimpleNamespace(
                PerSampleGradManager=Manager
            ),
            "openfold3.core.utils.permutation_alignment": source,
        }
        pilot, metrics = object(), object()
        chunk = Mock()
        original = self.dispatch.DispatchCounts

        def receive(*args):
            self.assertEqual(
                args,
                (
                    path,
                    rank,
                    "candidate-receive",
                    folder / f"rank-{rank}",
                    metrics,
                    pilot,
                    self.worker.queue_thread,
                ),
            )
            counter = self.dispatch.DispatchCounts(path.parent)
            try:
                counter.on_train_start(trainer, model)
                for i in (0, 1):
                    trainer.global_step = 201 + i
                    norm._fused()
                    norm._grad()
                    loss._prepare_lddt_reuse()
                    for _ in range(32):
                        loss._compiled_lddt_chunk()
                    if indexed:
                        for _ in range(count if i == 0 else 3):
                            source._split_ordered_groups()
                    counter.on_train_batch_end(trainer, model, None, None, i)
                    self.assertIsNone(counter.stack)
            except Exception as exc:
                counter.on_exception(trainer, model, exc)
                raise

        with (
            self.environment(indexed, rank) as (folder, path),
            patch.dict(sys.modules, modules),
            patch.object(self.worker.receive_rank, "run", side_effect=receive) as ipc,
            patch.object(compile_chunk, "install", return_value=chunk) as install,
            patch("builtins.print"),
        ):
            receipt = path.parent / "dispatch.json"
            receipt.unlink(missing_ok=True)
            try:
                self.worker.run(path, pilot, metrics, self.dispatch)
            finally:
                self.assertIs(self.dispatch.DispatchCounts, original)
                self.assertIs(loss._compiled_lddt_chunk, int)
                if indexed != swapped:
                    self.assertIs(source._split_ordered_groups, int)
            ipc.assert_called_once()
            install.assert_called_once_with(rank, smoke=False)
            self.assertEqual(chunk.finish_step.call_args_list, [call(201), call(202)])
            self.assertEqual(receipt.exists(), not rank)
            if not rank:
                expected = {
                    rerun.PREP_CALL: 1,
                    rerun.CHUNK_CALL: 32,
                    rerun.NORM_CALL: 1,
                    rerun.GRAD_CALL: 1,
                }
                if indexed:
                    expected[rerun.INDEX_CALL] = 20
                self.assertEqual(delivery.read(receipt), expected)

    def test_dispatch(self):
        root = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        smoke = delivery.read(root / "group-index-batch-768-2x8-smoke.json")
        self.assertEqual(
            (smoke["job"], smoke["first_calls"]), (9887, self.worker.FIRST_CALLS)
        )
        for indexed in (False, True):
            for rank in (0, 8, 15):
                with self.subTest(indexed=indexed, rank=rank):
                    self.exercise(indexed, rank)

    def test_wrong_dispatch(self):
        for indexed in (False, True):
            for rank in (0, 15):
                for flags in (dict(swapped=True), dict(optimizer=True)):
                    with (
                        self.subTest(indexed=indexed, rank=rank, flags=flags),
                        self.assertRaisesRegex(ValueError, "indexing route"),
                    ):
                        self.exercise(indexed, rank, **flags)
        for count in (0, 18, 22):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "indexing count"),
            ):
                self.exercise(True, 0, count=count)
