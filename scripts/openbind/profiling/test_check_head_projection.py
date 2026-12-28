"""Offline tests for the QKV direct-store evidence and its CPU tensor checks."""

import importlib.util
import json
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import check_head_projection as bench


def example(*, mismatch=None, lose=False):
    arms, comparisons = {}, {}
    for j, name in enumerate(bench.NAMES):
        bad = bool(j and mismatch)
        counts = {k: [0, 0] for k in bench.FIELDS}
        errors = {k: [0.0, 0.0] for k in bench.FIELDS}
        if bad:
            counts[mismatch][1], errors[mismatch][1] = 8, 0.03125
        arms[name] = dict(
            kernel=bench.evidence(name, dict(registers=80, shared_bytes=49152))
            if j
            else None,
            setup_ms=5.6,
            eager_forward_peak_bytes=(433 if j else 865) * 2**20,
            eager_total_peak_bytes=1024 * 2**20,
            checks_per_sample=15 if j else 43,
            mismatches=counts,
            max_abs=errors,
            exact=not bad,
        )
        if not j:
            continue
        fwd = (1.0 if lose else 0.5) + 0.1 * j
        pairs = [
            dict(
                **bench.schedule(name, i),
                forward_ms={"control": 1.0, name: fwd},
                backward_ms={"control": 2.0, name: 2.0},
                total_ms={"control": 3.0, name: 2.0 + fwd},
            )
            for i in range(28)
        ]
        comparisons[name] = dict(pairs=pairs, summary=bench.summary(name, pairs, arms))
    return dict(
        **bench.metadata(),
        control_pack=bench.pack_record([0.33] * 28),
        arms=arms,
        comparisons=comparisons,
        selected=bench.winner(comparisons),
    )


class TestHeadProjectionReceipt(unittest.TestCase):
    def test_balanced_selection(self):
        row = json.loads(json.dumps(example()))
        self.assertIs(bench.validate(row), row)
        self.assertEqual(row["selected"], bench.NAMES[1])
        for name, c in row["comparisons"].items():
            for i in range(2):
                for first in ("control", name):
                    self.assertEqual(
                        sum(
                            p["sample"] == i
                            and not p["warmup"]
                            and p["order"][0] == first
                            for p in c["pairs"]
                        ),
                        6,
                    )
            self.assertEqual(c["summary"]["total_ms"]["wins"], 24)
        self.assertIsNone(bench.validate(example(lose=True))["selected"])

    def test_failed_gradients_and_outputs_are_not_scored(self):
        name = bench.NAMES[1]
        for field in bench.FIELDS:
            row = example(mismatch=field)
            row["arms"][name]["max_abs"][field][1] = None
            self.assertIsNone(bench.validate(row)["selected"])
            self.assertIsNone(row["comparisons"][name]["summary"])
            self.assertEqual(len(row["comparisons"][name]["pairs"]), 28)
            row["comparisons"][name]["summary"] = example()["comparisons"][name][
                "summary"
            ]
            with self.assertRaises(ValueError):
                bench.validate(row)

    def test_bad_receipts(self):
        name = bench.NAMES[-1]
        for mutate in (
            lambda r: r.pop("control_pack"),
            lambda r: r["arms"].update(control=None),
            lambda r: r.update(selected=name),
            lambda r: r.update(rng_equal=1),
            lambda r: r.update(output_and_upstream_stride=[1]),
            lambda r: r["control_pack"].update(exact=False),
            lambda r: r["control_pack"].update(forward_sha256="wrong"),
            lambda r: r["control_pack"].update(written_bytes=0),
            lambda r: r["control_pack"]["ms"].pop(),
            lambda r: r["control_pack"].update(median_ms=0.01),
            lambda r: r["arms"]["control"].update(
                eager_forward_peak_bytes=bench.PACK_BYTES
            ),
            lambda r: r["arms"]["control"]["mismatches"]["dx"].__setitem__(1, 1),
            lambda r: r["arms"][name]["kernel"].update(sass_hgmma=1),
            lambda r: r["arms"][name]["kernel"].update(pack_calls=1),
            lambda r: r["arms"][name].update(checks_per_sample=14),
            lambda r: r["arms"][name].update(eager_total_peak_bytes=0),
            lambda r: r["arms"][name]["mismatches"]["dwv"].__setitem__(0, 128**2 + 1),
            lambda r: r["arms"][name]["max_abs"]["k"].__setitem__(0, 1.0),
            lambda r: r["comparisons"][name]["pairs"].reverse(),
            lambda r: r["comparisons"][name]["pairs"].pop(),
            lambda r: r["comparisons"][name]["pairs"][1]["total_ms"].update(
                control=3.8
            ),
            lambda r: r["comparisons"][name]["pairs"][0]["forward_ms"].update(
                control=float("nan")
            ),
            lambda r: r["comparisons"][name]["summary"]["forward_ms"].update(wins=7),
        ):
            row = example()
            mutate(row)
            with self.assertRaises(ValueError):
                bench.validate(row)

    def test_real_hopper_instructions_required(self):
        kernel = SimpleNamespace(
            n_regs=75,
            n_spills=0,
            metadata=SimpleNamespace(shared=49152),
            asm=dict(
                ptx="wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " * 4
                + "cp.async",
                cubin=b"placeholder",
            ),
        )
        stub = SimpleNamespace(path_to_cuobjdump=lambda: "cuobjdump")
        with (
            patch.dict(sys.modules, {"triton.tools.disasm": stub}),
            patch.object(bench.subprocess, "check_output") as dump,
        ):
            dump.return_value = "HGMMA " * 4
            self.assertEqual(bench.assembly(kernel, bench.NAMES[-1])["ptx_wgmma"], 4)
            for bad in ("HMMA " * 4, "HGMMA " * 4 + "STL ", "HGMMA " * 8):
                dump.return_value = bad
                with self.assertRaises(ValueError):
                    bench.assembly(kernel, bench.NAMES[-1])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
class TestHeadProjectionCPU(unittest.TestCase):
    def test_copy_and_bitwise_checks(self):
        import torch

        rng = torch.get_rng_state()
        n = 8
        samples, weights = bench.fixture("cpu", n)
        x, *dy = samples[0]
        rows = tuple(
            torch.nn.functional.linear(x, w.bfloat16())
            .view(1, n, n, 4, 32)
            .transpose(-2, -3)
            for w in weights
        )
        packed = tuple(v.contiguous() for v in rows)
        bench.check_pack(rows, packed, n)
        for bad in (rows, (*packed[:2], packed[0]), dy):
            with self.assertRaises(ValueError):
                bench.check_pack(rows, bad, n)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        packed[0].zero_()
        expected = (*packed, x, *weights)
        actual = tuple(t.clone() for t in expected)
        actual[0].flatten()[0] = -0.0
        actual[3].flatten()[1] = float("nan")
        actual[6].flatten()[2] = actual[6].flatten()[2] + 1
        arm = example()["arms"]["control"]
        bench.observe(arm, 0, actual, expected)
        self.assertFalse(arm["exact"])
        for k in ("q", "dx", "dwv"):
            self.assertEqual(arm["mismatches"][k], [1, 0])
        self.assertEqual(arm["max_abs"]["q"][0], 0.0)
        self.assertIsNone(arm["max_abs"]["dx"][0])
        self.assertAlmostEqual(arm["max_abs"]["dwv"][0], 1.0, places=5)

    @unittest.skipUnless(
        all(importlib.util.find_spec(m) for m in ("triton", "gemmi")),
        "requires Triton and project imports",
    )
    def test_capture_dispatch_with_cpu_standins(self):
        import torch

        from scripts.openbind.profiling import head_projection as op

        n = 8
        samples, weights = bench.fixture("cpu", n)
        x, *dy = samples[0]
        inputs = tuple(t.requires_grad_() for t in (x, *weights))

        class Gather:
            @staticmethod
            def apply(q, k, v, *dims):
                result = tuple(t.contiguous() for t in (q, k, v))
                bench.check_pack((q, k, v), result, n)
                return tuple(t.view(*dims) for t in result)

        def launch(x, w, out, name):
            result = torch.nn.functional.linear(x, w)
            out.copy_(result.view(1, n, n, 4, 32).transpose(-2, -3))
            return SimpleNamespace(asm={"cubin": b"same"})

        tpf = SimpleNamespace(_PackQKV=Gather)
        with (
            patch.dict(sys.modules, {"turbopairformer._triangle_attention": tpf}),
            patch.object(op, "SIZE", n),
            patch.object(op, "_device"),
            patch.object(op, "_launch", launch),
            patch.object(bench, "assembly", return_value={}) as inspected,
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "memory_allocated", return_value=0),
            patch.object(torch.cuda, "max_memory_allocated", return_value=1000),
            patch.object(torch.cuda, "CUDAGraph"),
            patch.object(torch.cuda, "graph", return_value=nullcontext()),
            patch.object(torch.cuda, "Event"),
        ):
            self.assertEqual(op.CONFIGS, bench.CONFIGS)
            stock, (_, _, _, expected) = bench.capture(
                Mock(), "control", inputs, dy, op, Gather
            )
            self.assertIsNone(stock["kernel"])
            for name in op.CONFIGS:
                arm, (_, _, _, actual) = bench.capture(
                    Mock(), name, inputs, dy, op, Gather
                )
                bench.observe(arm, 0, actual, expected)
                self.assertTrue(arm["exact"])
            self.assertEqual(inspected.call_count, 3)
            self.assertTrue(all(t.grad is None for t in inputs))
            with (
                patch.object(op, "project", lambda *args: op.reference(*args[:-1])),
                self.assertRaises(ValueError),
            ):
                bench.capture(Mock(), bench.NAMES[1], inputs, dy, op, Gather)
