"""Isolated dynamic expression checks on synthetic CPU tensors only.

Set OF3_CHUNK_CPU_INDUCTOR=1 to include a native CPU compilation. Default
graph capture uses the eager backend as in check_loss_compile.py.
"""

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compile_chunk as observer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = Path("openfold3/core/loss/diffusion.py")


def receipts(smoke):
    rows = []
    for step in range(201, 206 if smoke else 401):
        row = dict(
            rank=1,
            step=step,
            calls=32,
            graphs=1,
            height=3 * step,
            smoke=smoke,
            backend="inductor",
            threads=2,
        )
        if smoke:
            row.update(
                sampled=1,
                rng_equal=True,
                within_tolerance=True,
                loss_max_abs=1e-5,
                loss_l2=0.0,
                grad_max_abs=1e-7,
                grad_l2=1e-6,
            )
        rows.append(row)
    return rows


def snapshot(root):
    target = root / SOURCE
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / SOURCE, target)
    for name in ("loss-reuse", "loss-compile"):
        subprocess.run(
            ["git", "apply", str(HERE / f"{name}.patch")], cwd=root, check=True
        )
        yield target


class Receipts(unittest.TestCase):
    def test_overlay(self):
        def functions(path):
            return {
                node.name: ast.dump(node)
                for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef)
            }

        with tempfile.TemporaryDirectory() as tmp:
            reuse, candidate = (functions(p) for p in snapshot(Path(tmp)))
        self.assertEqual(candidate.keys() - reuse.keys(), {"_compiled_lddt_chunk"})
        self.assertEqual(
            {k for k in reuse if candidate[k] != reuse[k]}, {"run_low_mem_loss_fn"}
        )
        self.assertEqual(
            candidate["run_low_mem_loss_fn"],
            reuse["run_low_mem_loss_fn"].replace(
                "_reused_lddt_chunk", "_compiled_lddt_chunk"
            ),
        )

    def test_prefix_and_clean(self):
        for smoke in (True, False):
            rows = receipts(smoke)
            heights = [r["height"] for r in rows]
            self.assertEqual(
                observer.validate(rows, 1, smoke=smoke, heights=heights), heights
            )
            with self.assertRaises(ValueError):
                observer.validate(rows, 1, smoke=not smoke)
            with self.assertRaises(ValueError):
                observer.validate(rows, 1, smoke=smoke, heights=heights[::-1])
            for bad in (rows[:-1], rows[::-1], rows + rows[:1]):
                with self.assertRaises(ValueError):
                    observer.validate(bad, 1, smoke=smoke)
            for key, value in (
                ("rank", True),
                ("step", 200),
                ("height", 0),
                ("height", 1.5),
                ("smoke", not smoke),
                ("threads", 4),
                ("graphs", 2),
                ("calls", 16),
                ("backend", "eager"),
                ("other", 1),
                ("sampled", 0),
                ("rng_equal", False),
                ("within_tolerance", False),
                ("loss_l2", float("nan")),
                ("loss_max_abs", 1.01e-5),
                ("grad_l2", 1.01e-5),
                ("grad_max_abs", -1.0),
            ):
                bad = [*rows[:-1], {**rows[-1], key: value}]
                with self.subTest(smoke=smoke, key=key), self.assertRaises(ValueError):
                    observer.validate(bad, 1, smoke=smoke)

    def test_installation_and_thread_guard(self):
        with (
            patch.dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="8"),
            self.assertRaisesRegex(RuntimeError, "THREADS=2"),
        ):
            observer.install(0)
        with patch.dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="2"):
            tracker = observer.install(0)
            try:
                with self.assertRaises(RuntimeError):
                    observer.install(1)
                with self.assertRaises(ValueError):
                    tracker.finish_step(201)
            finally:
                tracker.remove()
                tracker.remove()
        with self.assertRaises(RuntimeError):
            observer.dispatch(None, None, reference=(), eps=0)


@contextmanager
def isolated():
    with tempfile.TemporaryDirectory() as tmp:
        _, path = snapshot(Path(tmp))
        spec = importlib.util.spec_from_file_location("of3_chunk_probe", path)
        module = importlib.util.module_from_spec(spec)
        # Dynamo resolves the expression's globals by importing its module.
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
            yield module


def exercise(backend):
    import torch

    from scripts.openbind.profiling import check_loss_reuse as replay

    torch.set_num_threads(2)
    torch.manual_seed(42)
    with isolated() as module, patch.object(observer, "_BACKEND", backend):
        # A fallback must not require a tracker, trigger compilation or invoke
        # the helper. Compare with stock before installing anything.
        for case in ("odd", "grad_gt", "eval", "chunk1", "double"):
            x, kwargs = replay.fixture(19, "cpu")
            if case == "odd":
                x = x[:, :31]
            if case == "grad_gt":
                kwargs["batch"]["ground_truth"]["atom_positions"].requires_grad_()
            if case == "double":
                x = x.double()
            size = 1 if case == "chunk1" else 2
            with torch.set_grad_enabled(case != "eval"):
                expected = replay.run(replay.stock, size, x, kwargs)[0]
                actual = replay.run(module, size, x, kwargs)[0]
            for a, b in zip(expected, actual, strict=True):
                replay.same(a, b)

        heights = [127, 90, 73, 83, 117]
        tracker = observer.install(1, smoke=True)
        try:
            rows = []
            for step, n in enumerate(heights, 201):
                sample = replay.fixture(n, "cpu")
                if step == 204:
                    sample[1]["loss_token_mask"].zero_()
                initial = torch.get_rng_state()
                actual = replay.run(module, 2, *sample)[0]
                assert tracker.expression is module._reused_lddt_chunk
                observed = tracker.sample
                # The first live two-sample slice, including the true
                # nonuniform upstream gradient from replay.run.
                assert observed.x.data_ptr() == sample[0].data_ptr()
                replay.same(observed.output, actual[0][:, :2])
                replay.same(observed.grads["input"], actual[1][:, :2])
                row = tracker.finish_step(step)
                assert not observed.handles and tracker.sample is None
                assert row["calls"] == 32 and row["graphs"] == 1
                assert row["within_tolerance"] and row["rng_equal"]
                assert torch.equal(initial, torch.get_rng_state())
                if step == 204:
                    assert not any(row[k] for k in observer._ERRORS)
                rows.append(row)
            assert json.loads(json.dumps(rows, allow_nan=False)) == rows
            if backend == "inductor":
                observer.validate(rows, 1, heights=heights)
        finally:
            tracker.remove()

        if backend == "eager":
            # Clean runs keep only integer counts and heights. Any observer
            # hook or eager comparison in this mode is a regression.
            tracker = observer.install(2)
            try:
                with patch.object(observer, "_Sample", side_effect=AssertionError):
                    for step, n in enumerate((19, 33), 201):
                        replay.run(module, 2, *replay.fixture(n, "cpu"))
                        row = tracker.finish_step(step)
                        assert not row["smoke"] and row["height"] == n
                        assert row["graphs"] == 1 and row["calls"] == 32
                        assert not set(row).intersection(observer._ERRORS)
            finally:
                tracker.remove()

        x = torch.tensor([0.0])
        for wrong in (torch.ones(1), torch.tensor([float("nan")])):
            try:
                observer._errors((x, x), (x, wrong))
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid zero or nonfinite result passed")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class DynamicCPU(unittest.TestCase):
    def run_backend(self, backend):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                TORCHINDUCTOR_CACHE_DIR=tmp,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
            )
            command = (
                "from scripts.openbind.profiling.test_compile_chunk import exercise\n"
                f"exercise({backend!r})"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    command,
                ],
                env=env,
                cwd=ROOT,
                check=True,
                timeout=180,
            )

    def test_dynamic_capture(self):
        self.run_backend("eager")

    @unittest.skipUnless(
        os.getenv("OF3_CHUNK_CPU_INDUCTOR") == "1", "Opt-in CPU compile"
    )
    def test_cpu_inductor(self):
        self.run_backend("inductor")
