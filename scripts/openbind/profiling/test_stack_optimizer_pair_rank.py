"""Exercise the pinned first-batch dispatch with a synthetic trainer and IPC."""

import json
import os
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.openbind.profiling import compile_chunk, rerun
from scripts.openbind.profiling import stack_optimizer_pair as pair
from scripts.openbind.profiling import stack_optimizer_pair_rank as worker
from scripts.openbind.profiling.stack_optimizer_pair_prepare import adapt


class OptimizerWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = cls.root = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            candidate_name="stack-compile",
            experiment="stack-compile",
            turbo_runtime=8399,
            shared_prefetch=8,
            receiver_pair=True,
            receiver_loop=True,
        )
        adapt(root, plan)
        for key in pair.KEYS:
            base = root / pair.side(key)
            folder = base / "turbo-768-off.test"
            folder.mkdir()
            run = base / "runs/compare-turbo-768-9500"
            run.mkdir()
            (run / "runner.yaml").touch()
            (folder / "run").write_text(str(run))
            helpers = base / "src/scripts/openbind"
            assert rerun.sha(helpers / "dispatch.py") == rerun.STACK_HOOKS
        spec = spec_from_file_location("test_dispatch", helpers / "dispatch.py")
        cls.dispatch = module_from_spec(spec)
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            spec.loader.exec_module(cls.dispatch)

    def environment(self, key, rank):
        base = self.root / pair.side(key)
        folder = base / "turbo-768-off.test"
        path = base / "runs/compare-turbo-768-9500/runner.yaml"
        entry = base / "src/scripts/openbind/profiling" / pair.ENTRY
        env = dict(
            PAIR_ROOT=str(self.root),
            RUN_KEY=key,
            ATTEMPT=str(folder),
            MODE="off",
            STOP="400",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="8",
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            SLURM_JOB_ID="9500",
            SLURM_PROCID=str(rank),
            SLURM_LOCALID=str(rank),
            RUNTIME="8399",
            PARENT="parent-cueq-384-8051",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            C=str(base),
            OF3_OBSERVE=str(self.root / "observations" / key),
        )
        return env, folder, path, entry

    def test_role_and_env_guards(self):
        for key in pair.KEYS:
            env, folder, path, entry = self.environment(key, 7)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(worker, "__file__", str(entry)),
            ):
                self.assertEqual(worker.role(path), (folder, 7, key == pair.KEYS[1]))
                for change in (
                    dict(RUN_KEY="candidate-receive"),
                    dict(RUN_KEY=next(k for k in pair.KEYS if k != key)),
                    dict(STOP="205"),
                    dict(MODE="markers"),
                    dict(OF3_REPLAY="1"),
                    dict(OF3_OUTER_ONLY="1"),
                    dict(OF3_NODES="2"),
                    dict(SLURM_LOCALID="0"),
                    dict(SLURM_NTASKS="16"),
                    dict(SLURM_JOB_ID="9501"),
                    dict(TORCHINDUCTOR_COMPILE_THREADS="1"),
                ):
                    with (
                        self.subTest(change=change),
                        patch.dict(os.environ, change),
                        self.assertRaises(ValueError),
                    ):
                        worker.role(path)
                with self.assertRaises(ValueError):
                    worker.role(path.with_name("other.yaml"))
                with (
                    patch.object(worker, "__file__", str(path)),
                    self.assertRaises(ValueError),
                ):
                    worker.role(path)

    def exercise(self, batched, rank, *, mismatch=False, repeats=1):
        key = pair.KEYS[int(batched)]
        env, folder, path, entry = self.environment(key, rank)
        receipt = path.parent / "dispatch.json"
        receipt.unlink(missing_ok=True)
        pilot, metrics = object(), object()
        trainer = SimpleNamespace(global_rank=rank, is_global_zero=not rank)
        chunk = Mock()
        operations = []

        class Manager:
            pass

        def rescale(self):
            operations.append("scaled")

        if batched != mismatch:
            Manager._foreach_rescale = rescale
        model = SimpleNamespace(grad_manager=Manager())
        layer = SimpleNamespace(forward=object())
        loss = SimpleNamespace(_prepare_lddt_reuse=int, _compiled_lddt_chunk=int)
        multiplication = "openfold3.core.model.layers.triangular_multiplicative_update"
        modules = {
            "openfold3.core.model.layers.triangular_attention": SimpleNamespace(
                TriangleAttention=layer
            ),
            multiplication: SimpleNamespace(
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
                _PairLayerNorm=SimpleNamespace(_fused=int, _grad=int)
            ),
            "openfold3.core.loss.diffusion": loss,
            "openfold3.core.utils.grad_manager": SimpleNamespace(
                PerSampleGradManager=Manager
            ),
        }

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
                    worker.queue_thread,
                ),
            )
            counter = self.dispatch.DispatchCounts(path.parent)
            try:
                counter.on_train_start(trainer, model)
                for i in (0, 1):
                    trainer.global_step = 201 + i
                    loss._prepare_lddt_reuse()
                    for _ in range(32):
                        loss._compiled_lddt_chunk()
                    if batched:
                        for _ in range(repeats):
                            model.grad_manager._foreach_rescale()
                    counter.on_train_batch_end(trainer, model, None, None, i)
                    self.assertIsNone(counter.stack)
            except Exception as exc:
                counter.on_exception(trainer, model, exc)
                raise

        original = self.dispatch.DispatchCounts
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.dict(sys.modules, modules),
                patch.object(worker, "__file__", str(entry)),
                patch.object(worker.receive_rank, "run", side_effect=receive) as ipc,
                patch.object(compile_chunk, "install", return_value=chunk) as install,
                patch("builtins.print"),
            ):
                worker.run(path, pilot, metrics, self.dispatch)
                ipc.assert_called_once()
                install.assert_called_once_with(rank, smoke=False)
        finally:
            self.assertIs(self.dispatch.DispatchCounts, original)
            self.assertIs(loss._compiled_lddt_chunk, int)
            if batched != mismatch:
                self.assertIs(Manager._foreach_rescale, rescale)
        self.assertEqual(chunk.finish_step.call_args_list, [call(201), call(202)])
        self.assertEqual(operations, ["scaled", "scaled"] if batched else [])
        self.assertEqual(receipt.exists(), not rank)
        if not rank:
            counts = json.loads(receipt.read_text())
            self.assertEqual(counts[rerun.PREP_CALL], 1)
            self.assertEqual(counts[rerun.CHUNK_CALL], 32)
            if batched:
                self.assertEqual(counts[rerun.CLIP_CALL], 1)
            else:
                self.assertNotIn(rerun.CLIP_CALL, counts)

    def test_both_roles_and_first_batch_scope(self):
        for batched in (False, True):
            for rank in (0, 7):
                with self.subTest(batched=batched, rank=rank):
                    self.exercise(batched, rank)

    def test_reject_wrong_arm_and_count(self):
        for batched in (False, True):
            for rank in (0, 7):
                with self.assertRaisesRegex(ValueError, "optimizer route"):
                    self.exercise(batched, rank, mismatch=True)
        for count in (0, 2):
            with self.assertRaisesRegex(ValueError, "rescale count"):
                self.exercise(True, 0, repeats=count)


if __name__ == "__main__":
    unittest.main()
