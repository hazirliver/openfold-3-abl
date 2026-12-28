"""Exercise only the private clean stack-loop overlays in a temporary tree."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import compile_chunk, rerun

LOSS = "d821a0c217e995419b84e6f5344b6918606acb927acc4530021649bc628d26d8"
HOOKS = "1307bb5334ef9cd1051da21340f8766d15207f76989aefb186f6db9cc4ff5cf1"
EXPECTED = [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]


class StackLoopHooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        rerun.snapshot(root, rerun.BASE)
        loss = root / rerun.EXPERIMENTS["loss-compile"]
        hook = root / "scripts/openbind/dispatch.py"
        hook.parent.mkdir(parents=True)
        hook.write_bytes((rerun.HERE.parent / "dispatch.py").read_bytes())

        def apply(name):
            subprocess.run(
                ["git", "apply", str(rerun.HERE / f"{name}.patch")],
                cwd=root,
                check=True,
            )

        apply("loss-reuse")
        apply("loss-compile")
        apply("compile-chunk-hooks")
        apply("stack-dispatch")
        cls.original = loss.read_text()
        cls.before = rerun.sha(loss), rerun.sha(hook)
        apply("stack-loop-guard")
        apply("stack-loop-dispatch")
        cls.after = rerun.sha(loss), rerun.sha(hook)
        cls.guarded = loss.read_text()
        namespace = {}
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            exec(compile(hook.read_bytes(), str(hook), "exec"), namespace)
        cls.callback = namespace["DispatchCounts"]

    def test_pinned_layers(self):
        self.assertEqual(self.before, (rerun.CHUNK_SOURCE, rerun.STACK_HOOKS))
        self.assertEqual(self.after, (LOSS, HOOKS))
        self.assertEqual(
            self.guarded,
            self.original.replace(
                "import logging\n", "import logging\nimport os\n"
            ).replace(
                "def _can_reuse_lddt(x, kwargs, chunk_size):\n",
                "def _can_reuse_lddt(x, kwargs, chunk_size):\n"
                '    if os.getenv("OF3_TRIANGLE_BACKEND") != "turbo":\n'
                "        return False\n",
            ),
        )

    def test_guard_precedes_original_checks(self):
        # Evaluate the staged predicate alone, without any model imports.
        tree = ast.parse(self.guarded)
        tree.body = [
            n for n in tree.body if getattr(n, "name", None) == "_can_reuse_lddt"
        ]
        enabled = Mock(return_value=False)
        namespace = dict(os=os, torch=SimpleNamespace(is_grad_enabled=enabled))
        exec(compile(tree, "guard", "exec"), namespace)
        for backend in (None, "cueq", "native", "turbomul", "turboatt", "turbo"):
            with self.subTest(backend=backend), patch.dict(os.environ):
                os.environ.pop("OF3_TRIANGLE_BACKEND", None)
                if backend is not None:
                    os.environ["OF3_TRIANGLE_BACKEND"] = backend
                enabled.reset_mock()
                self.assertFalse(namespace["_can_reuse_lddt"](None, None, 2))
                self.assertEqual(enabled.call_count, int(backend == "turbo"))

    def exercise(
        self, key, rank=0, *, backend=None, mode="off", leak=False, omit_clip=False
    ):
        def noop():
            pass

        class Norm:
            def _fused(self, direct):
                if direct:
                    self._grad()

            def _grad(self):
                pass

        candidate = key.startswith("candidate-")
        active = not key.startswith("native-")
        backend = backend or ("turbo" if active else "native")
        loss = SimpleNamespace(_prepare_lddt_reuse=noop, _compiled_lddt_chunk=noop)
        # The control source does not define the candidate clipping helper.
        grad = SimpleNamespace(**({"_foreach_rescale": noop} if candidate else {}))
        triangle = SimpleNamespace(forward=noop)
        layers = "openfold3.core.model.layers"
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
            "openfold3.core.utils.grad_manager": SimpleNamespace(
                PerSampleGradManager=grad
            ),
        }
        trainer = SimpleNamespace(
            is_global_zero=rank == 0, global_rank=rank, global_step=200
        )
        original = Norm._fused, Norm._grad
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                RUN_KEY=key,
                PAIR_ROOT=temp,
                MODE=mode,
                OF3_TRIANGLE_BACKEND=backend,
            ),
            patch.dict(sys.modules, modules),
            patch.object(compile_chunk, "install") as install,
        ):
            root = Path(temp)
            (root / "plan.json").write_text(json.dumps(dict(expected_calls=EXPECTED)))
            observer = install.return_value
            observer.finish_step.side_effect = lambda step: dict(
                rank=rank,
                step=step,
                calls=32,
                graphs=1,
                threads=2,
                backend="inductor",
                height=step + 7,
                smoke=False,
            )
            callback = self.callback(root)
            callback.on_train_start(trainer, None)
            if active:
                install.assert_called_once_with(rank, smoke=False)
            else:
                install.assert_not_called()
            if rank == 0:
                self.assertEqual(callback.expected, EXPECTED if candidate else [])
            if active or leak:
                for i in range(492):
                    Norm()._fused(i < 468)
                loss._prepare_lddt_reuse()
                for _ in range(32):
                    loss._compiled_lddt_chunk()
            if candidate and not omit_clip:
                grad._foreach_rescale()
            try:
                for i in range(200):
                    trainer.global_step = i + 201
                    callback.on_train_batch_end(trainer, None, None, None, i)
            except RuntimeError as exc:
                callback.on_exception(trainer, None, exc)
                observer.remove.assert_called_once()
                self.assertFalse(callback.path.exists())
                raise
            finally:
                self.assertEqual((Norm._fused, Norm._grad), original)
                self.assertIs(loss._prepare_lddt_reuse, noop)
                self.assertIs(loss._compiled_lddt_chunk, noop)
                if candidate:
                    self.assertIs(grad._foreach_rescale, noop)
            receipts = list(root.glob("chunk-*.json"))
            if active:
                observer.remove.assert_called_once()
                self.assertEqual(receipts, [root / f"chunk-{rank:05d}.json"])
                heights = compile_chunk.validate(
                    json.loads(receipts[0].read_bytes()), rank, smoke=False
                )
                self.assertEqual(heights, list(range(208, 408)))
            else:
                self.assertEqual(receipts, [])
                observer.finish_step.assert_not_called()
            if rank:
                self.assertFalse(callback.path.exists())
                return
            used = int(active or leak)
            expected = {
                rerun.NORM_CALL: 492 * used,
                rerun.GRAD_CALL: 468 * used,
                rerun.PREP_CALL: used,
                rerun.CHUNK_CALL: 32 * used,
            }
            if candidate:
                expected[rerun.CLIP_CALL] = 1
            self.assertEqual(json.loads(callback.path.read_bytes()), expected)

    def test_all_clean_routes(self):
        for key in ("native-1", "turbo-2", "candidate-3"):
            for rank in (0, 7):
                with self.subTest(key=key, rank=rank):
                    self.exercise(key, rank)

    def test_native_leaks_visible(self):
        self.exercise("native-1", leak=True)

    def test_no_missing_clip(self):
        with self.assertRaisesRegex(RuntimeError, "_foreach_rescale"):
            self.exercise("candidate-1", omit_clip=True)

    def test_reject_wrong_route_or_diagnostic(self):
        for key, kwargs in (
            ("native-1", dict(backend="turbo")),
            ("turbo-1", dict(backend="native")),
            ("candidate-1", dict(mode="markers")),
            ("candidate-smoke", {}),
            ("candidate-phases", {}),
            ("turboatt-1", {}),
        ):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(RuntimeError, "clean stack-loop"),
            ):
                self.exercise(key, **kwargs)


if __name__ == "__main__":
    unittest.main()
