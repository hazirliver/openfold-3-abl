"""Synthetic CPU checks and offline SM90 compilation for head_projection."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton", "gemmi")),
    "Requires PyTorch, Triton and the project runtime",
)
class ProjectionTest(unittest.TestCase):
    def test_contract(self):
        import torch

        from scripts.openbind.profiling import head_projection as op

        name = next(iter(op.CONFIGS))
        for config in (None, 1, [], "other"):
            with self.assertRaisesRegex(ValueError, "tile"):
                op.options(config)
        with torch.device("meta"):
            x = torch.empty(1, 768, 768, 128, dtype=torch.bfloat16)
            w = torch.empty(128, 128, dtype=torch.bfloat16)
            y = torch.empty(1, 768, 4, 768, 32, dtype=torch.bfloat16)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            op.launch(x, w, y, name)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "H100"):
                op.launch(x, w, y, name)
            for args in (
                (x.float(), w, y),
                (x[0], w, y),
                (x.transpose(1, 2), w, y),
                (x, w.T, y),
                (x, w.float(), y),
                (x, w._neg_view(), y),
                (x, w, y[:, :, :1]),
                (x, w, y.transpose(2, 3)),
                (x, w, y.float()),
            ):
                with self.assertRaisesRegex(ValueError, "layout"):
                    op.launch(*args, name)
            with self.assertRaisesRegex(ValueError, "layout"):
                op.project(x, w, w, w, name)
            with self.assertRaisesRegex(ValueError, "detached"):
                op.launch(x, w, y.requires_grad_(), name)
        x = torch.empty(1, 16, 16, 128, dtype=torch.bfloat16)
        weights = [torch.empty(128, 128) for _ in range(3)]
        with torch.no_grad(), patch.object(op, "SIZE", 16), patch.object(op, "_device"):
            with self.assertRaisesRegex(ValueError, "independent"):
                op.project(x, weights[0], weights[1], weights[0], name)
            with self.assertRaisesRegex(ValueError, "independent"):
                op.launch(x, weights[0].bfloat16(), x.view(1, 16, 4, 16, 32), name)
            misaligned = torch.frombuffer(
                bytearray(x.nbytes + 2), dtype=x.dtype, offset=2
            ).view_as(x)
            with self.assertRaisesRegex(ValueError, "aligned"):
                op.project(misaligned, *weights, name)

    def test_autograd(self):
        """Exercise real cast, inverse layout and accumulation with CPU substitutes."""
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        from scripts.openbind.profiling import head_projection as op

        size, config = 16, next(iter(op.CONFIGS))
        shape = (1, size, 4, size, 32)
        rng = torch.Generator().manual_seed(145)
        x = torch.randn(1, size, size, 128, generator=rng).bfloat16().requires_grad_()
        ws = [
            torch.randn(128, 128, generator=rng, requires_grad=True) for _ in range(3)
        ]
        dy = tuple(torch.randn(shape, generator=rng).bfloat16() for _ in ws)
        copies = [t.detach().clone() for t in (x, *ws, *dy)]
        packs, projections = [], []
        check = self

        class Pack(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, *dims):
                check.assertEqual(dims, shape[1:])
                for t in (q, k, v):
                    check.assertEqual(t.shape, shape)
                    check.assertEqual(t.dtype, torch.bfloat16)
                    check.assertTrue(t.transpose(-2, -3).is_contiguous())
                packs.append(1)
                return tuple(t.contiguous().view(*dims) for t in (q, k, v))

            @staticmethod
            def backward(ctx, *grad):
                return (*(t.view(shape) for t in grad), None, None, None, None)

        def launch(a, w, out, tile):
            self.assertEqual(tile, config)
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(w.dtype, torch.bfloat16)
            y = torch.nn.functional.linear(a, w)
            out.copy_(y.view(1, size, size, 4, 32).transpose(-2, -3))
            projections.append(1)

        def run(fn, mode):
            with (
                torch.set_grad_enabled(mode != "no_grad"),
                torch.amp.autocast("cpu", dtype=torch.bfloat16),
                set_checkpoint_early_stop(False),
            ):
                out = (
                    checkpoint(fn, x, *ws, use_reentrant=False)
                    if mode == "checkpoint"
                    else fn(x, *ws)
                )
                self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(len({y.data_ptr() for y in out}), 3)
            for y in out:
                self.assertEqual(y.shape, shape)
                self.assertTrue(y.is_contiguous())
                self.assertEqual(y.requires_grad, mode != "no_grad")
            if mode == "no_grad":
                return out
            return (*out, *torch.autograd.grad(out, (x, *ws), dy))

        def candidate(*args):
            return op.project(*args, config)

        state = torch.get_rng_state()
        with (
            patch.object(op, "SIZE", size),
            patch.object(op, "_device"),
            patch.object(op, "_launch", launch),
            patch.dict(
                sys.modules,
                {"turbopairformer._triangle_attention": SimpleNamespace(_PackQKV=Pack)},
            ),
        ):
            for mode in ("no_grad", "plain", "checkpoint"):
                packs.clear()
                projections.clear()
                ref = run(op.reference, mode)
                got = run(candidate, mode)
                count = 2 if mode == "checkpoint" else 1
                self.assertEqual((len(packs), len(projections)), (count, 3 * count))
                for a, b in zip(ref, got, strict=True):
                    self.assertEqual((a.dtype, a.stride()), (b.dtype, b.stride()))
                    self.assertTrue(
                        torch.equal(a.view(torch.int16), b.view(torch.int16))
                    )
            self.assertEqual(got[3].dtype, torch.bfloat16)
            self.assertTrue(all(g.dtype == torch.float32 for g in got[4:]))
            # Ensure this seed is sensitive to merging or reordering the dx terms.
            q, k, v = (
                g.transpose(-2, -3).reshape(-1, 128).mm(w.detach().bfloat16())
                for g, w in zip(dy, ws, strict=True)
            )
            self.assertFalse(torch.equal((v + k) + q, (q + k) + v))
            self.assertTrue(torch.equal(got[3].view(-1, 128), (v + k) + q))
            out = candidate(x, *ws)
            with self.assertRaisesRegex(ValueError, "upstream"):
                torch.autograd.grad(
                    out, (x, *ws), (*dy[:2], dy[2][..., :1].expand(shape))
                )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for t, c in zip((x, *ws, *dy), copies, strict=True):
            self.assertTrue(torch.equal(t, c))

    def test_interpreter(self):
        import triton

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Interpreter adapters target Triton 3.6")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_head_projection "
                "import rehearsal; rehearsal()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(
                os.environ,
                TRITON_INTERPRET="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
            check=True,
            timeout=90,
        )

    def test_offline_sm90(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from scripts.openbind.profiling import head_projection as op

        if (
            not triton.__version__.startswith("3.6.")
            or os.environ.get("TRITON_INTERPRET") == "1"
        ):
            self.skipTest("Offline PTX checks target Triton 3.6 compiler")
        dump = Path(triton.__file__).parent / "backends/nvidia/bin/cuobjdump"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TRITON_CACHE_DIR=tmp),
        ):
            for name, (m, n, k, warps, stages) in op.CONFIGS.items():
                self.assertEqual((768 % m, 128 % n, 128 % k), (0, 0, 0))
                tile, flags = op.options(name)
                source = ASTSource(
                    op._project,
                    signature=dict.fromkeys(("X", "W", "Y"), "*bf16")
                    | dict.fromkeys(tile, "constexpr"),
                    constexprs=tile,
                    attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
                )
                result = triton.compile(
                    source, target=GPUTarget("cuda", 90, 32), options=flags
                )
                self.assertTrue(result.asm["cubin"])
                self.assertLessEqual(result.metadata.shared, 65536)
                ptx = result.asm["ptx"]
                atom = f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16"
                self.assertEqual(ptx.count(atom), k // 16)
                self.assertEqual("cp.async" in ptx, stages > 1)
                lanes = m * n // (warps * 32)
                self.assertEqual(
                    ptx.count("cvt.rn.bf16.f32") + 2 * ptx.count("cvt.rn.bf16x2.f32"),
                    lanes,
                )
                self.assertEqual(ptx.count("st.global"), lanes // 8)
                self.assertEqual(ptx.count("st.global.v4.b32"), lanes // 8)
                for bad in ("atom.", "tf32", "ld.local", "st.local"):
                    self.assertNotIn(bad, ptx)
                if dump.is_file():
                    cubin = Path(tmp) / "kernel.cubin"
                    cubin.write_bytes(result.asm["cubin"])
                    sass = subprocess.check_output(
                        [dump, "--dump-sass", cubin], text=True
                    )
                    self.assertEqual(sass.count("HGMMA"), k // 16)
                    self.assertNotRegex(sass, r"\b(LDL|STL)\b")


def rehearsal():
    """Check the actual Triton kernel's head permutation and final BF16 round.

    Adapt BF16 interpretation to Triton 3.6. Use FP32-exact sums so this
    check is independent of host and device reduction order.
    """
    import numpy as np
    import torch
    import triton.runtime.interpreter as interpreter

    from scripts.openbind.profiling import head_projection as op

    tl = op.tl
    convert = interpreter._convert_float

    def cast(data, src, dst, mode):
        if src == tl.float32 and dst == tl.bfloat16:
            return torch.from_numpy(data).bfloat16().view(torch.uint16).numpy()
        return convert(data, src, dst, mode)

    def dot(builder, a, b, acc, precision, max_num_imprecise_acc):
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        x = (a.data.astype(np.uint32) << 16).view(np.float32)
        w = (b.data.astype(np.uint32) << 16).view(np.float32)
        return interpreter.TensorHandle(x @ w + acc.data, tl.float32)

    size = 128
    gen = torch.Generator().manual_seed(42)
    x = torch.randint(-16, 17, (1, size, size, 128), generator=gen).bfloat16() / 16
    w = torch.randint(-16, 17, (128, 128), generator=gen).bfloat16() / 64
    raw = torch.nn.functional.linear(x.float(), w.float())
    assert not torch.equal(raw.bfloat16().float(), raw)
    ref = raw.bfloat16().view(1, size, size, 4, 32).transpose(-2, -3).contiguous()
    copies = [x.clone(), w.clone()]
    with (
        torch.no_grad(),
        patch.object(op, "SIZE", size),
        patch.object(op, "_device"),
        patch.object(interpreter, "_convert_float", cast),
        patch.object(interpreter.InterpreterBuilder, "create_dot", dot),
    ):
        for name in op.CONFIGS:
            y = torch.full_like(ref, float("nan"))
            op.launch(x, w, y, name)
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), name
            assert torch.equal(x, copies[0]) and torch.equal(w, copies[1])


if __name__ == "__main__":
    unittest.main()
