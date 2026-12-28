"""Exercise the stacked benchmark overlays in a temporary pinned source tree."""

import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import compile_chunk, rerun


def load(path):
    module = ModuleType(path.stem)
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    return module


class StackOverlays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        rerun.snapshot(root, rerun.BASE)
        cls.blocks = root / rerun.EXPERIMENTS["pair-grad"]
        dispatch = root / "scripts/openbind/dispatch.py"
        dispatch.parent.mkdir(parents=True)
        dispatch.write_bytes((rerun.HERE.parent / "dispatch.py").read_bytes())

        def apply(name):
            subprocess.run(
                ["git", "apply", str(rerun.HERE / f"{name}.patch")],
                cwd=root,
                check=True,
            )

        for name in ("hybrid-attn", "pair-norm", "pair-bf16", "pair-grad"):
            apply(name)
        cls.unguarded = cls.blocks.read_text()
        apply("stack-guard")
        apply("compile-chunk-hooks")
        cls.chunk_digest = rerun.sha(dispatch)
        apply("stack-dispatch")
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            cls.callback = load(dispatch).DispatchCounts

    def test_layers(self):
        self.assertEqual(self.chunk_digest, rerun.CHUNK_HOOKS)
        self.assertEqual(
            self.blocks.read_text(),
            self.unguarded.replace(
                "from abc import", "import os\nfrom abc import"
            ).replace(
                "if c_z == 128:",
                'if c_z == 128 and os.getenv("OF3_TRIANGLE_BACKEND") == "turbo":',
            ),
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Needs CPU PyTorch")
    def test_real_constructor(self):
        import numpy as np
        import torch

        blocks = load(self.blocks)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for backend in (None, "native", "cueq", "turboatt", "turbo"):
            with self.subTest(backend=backend), patch.dict(os.environ):
                if backend is None:
                    os.environ.pop("OF3_TRIANGLE_BACKEND", None)
                else:
                    os.environ["OF3_TRIANGLE_BACKEND"] = backend
                for width in (64, 128):
                    pair = blocks.PairBlock(
                        width, width, 32, 4, "swiglu", 4, 0.25, False, 1e8
                    )
                    expected = (
                        blocks._PairLayerNorm
                        if backend == "turbo" and width == 128
                        else blocks.LayerNorm
                    )
                    for layer in (
                        pair.tri_att_start,
                        pair.tri_att_end,
                        pair.pair_transition,
                    ):
                        self.assertIs(type(layer.layer_norm), expected)

    def exercise(self, key, rank=0, *, leak=False, fail=False):
        class Norm:
            def _fused(self, bf16):
                return self._grad() if bf16 else 1

            def _grad(self):
                return 2

        def noop():
            pass

        # Only the imports reached by the staged callback need stand-ins.
        layers = "openfold3.core.model.layers"
        triangle = SimpleNamespace(forward=noop)
        loss = SimpleNamespace(_prepare_lddt_reuse=noop, _compiled_lddt_chunk=noop)
        modules = {
            "openfold3.core.model.latent.base_blocks": SimpleNamespace(
                _PairLayerNorm=Norm
            ),
            f"{layers}.triangular_attention": SimpleNamespace(
                TriangleAttention=triangle
            ),
            f"{layers}.triangular_multiplicative_update": SimpleNamespace(
                TriangleMultiplicativeUpdate=triangle,
                BaseTriangleMultiplicativeUpdate=SimpleNamespace(
                    _combine_projections=noop
                ),
                _cueq_triangle_mult=noop,
            ),
            "openfold3.core.model.primitives.attention": SimpleNamespace(
                _attention=noop, _triton_evo_attn=noop, _cueq_triangle_attn=noop
            ),
            "openfold3.core.loss.diffusion": loss,
        }
        candidate = key.startswith("candidate-")
        active = not key.startswith("native-") or leak
        expected = [rerun.PREP_CALL, rerun.CHUNK_CALL]
        trainer = SimpleNamespace(
            is_global_zero=rank == 0, global_rank=rank, global_step=200
        )
        original = (Norm._fused, Norm._grad)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, RUN_KEY=key, PAIR_ROOT=temp),
            patch.dict(sys.modules, modules),
            patch.object(compile_chunk, "install") as install,
        ):
            (Path(temp) / "plan.json").write_text(
                json.dumps(dict(expected_calls=expected))
            )
            callback = self.callback(temp)
            callback.on_train_start(trainer, None)
            if candidate:
                install.assert_called_once_with(rank, smoke=key == "candidate-smoke")
            else:
                install.assert_not_called()
            if rank == 0:
                self.assertEqual(callback.expected, expected if candidate else [])
            if active:
                self.assertEqual(Norm()._fused(False), 1)
                self.assertEqual(Norm()._fused(True), 2)
            if fail:
                callback.on_exception(trainer, None, RuntimeError())
                self.assertFalse(callback.path.exists())
            else:
                if candidate:
                    loss._prepare_lddt_reuse()
                    for _ in range(32):
                        loss._compiled_lddt_chunk()
                trainer.global_step = 201
                callback.on_train_batch_end(trainer, None, None, None, 0)
                if rank:
                    self.assertFalse(callback.path.exists())
                    self.assertFalse(callback.counts)
                else:
                    calls = {
                        rerun.NORM_CALL: 2 if active else 0,
                        rerun.GRAD_CALL: 1 if active else 0,
                    }
                    if candidate:
                        calls.update({rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32})
                    self.assertEqual(json.loads(callback.path.read_bytes()), calls)
                    Norm()._fused(True)
                    self.assertEqual(dict(callback.counts), calls)
            self.assertEqual((Norm._fused, Norm._grad), original)
            self.assertIs(loss._compiled_lddt_chunk, noop)
            self.assertIs(loss._prepare_lddt_reuse, noop)

    def test_first_batch(self):
        for key in ("native-1", "turbo-1", "candidate-1", "candidate-smoke"):
            for rank in (0, 1):
                with self.subTest(key=key, rank=rank):
                    self.exercise(key, rank)

    def test_native_leak_visible(self):
        self.exercise("native-1", leak=True)

    def test_exception_restores_hooks(self):
        self.exercise("candidate-smoke", fail=True)
