"""CPU layout and dispatch parity plus portable H100 receipt checks."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import check_bmm_pack as b


def example():
    """Strictly synthetic row for the standard-library probe roundtrip."""
    cases = []
    for swapped in (False, True):
        pairs = []
        for i in range(b.WARMUP + b.PAIRS):
            pairs.append(
                dict(
                    **b.flags(i),
                    forward_ms=dict(native=5.0, packed=2.0),
                    backward_ms=dict(native=14.0, packed=6.0),
                    total_ms=dict(native=19.0, packed=8.0),
                    wall_ms=dict(native=19.5, packed=8.4),
                    extra_peak_mib=dict(native=2200.0, packed=2250.0),
                )
            )
        profile = [
            dict(
                same_gemm=True,
                device_fill=True,
                native_copies=2,
                tile_launches=2,
                copy_id_pair=True,
                mixed_id_pair=i >= 2,
                gemm_id=True,
                matches_inner_ids=True,
                native_copy_us=4000.0,
                packed_copy_us=700.0,
            )
            for i in range(4)
        ]
        cases.append(
            dict(
                swapped=swapped,
                calls=b.expected_calls(swapped),
                verified_packs=8,
                pairs=pairs,
                profile=profile,
                **b.summaries(pairs),
            )
        )
    return dict(**b.metadata(), cases=cases)


class ProbeTest(unittest.TestCase):
    def test_trace_failure_is_bounded_and_anonymous(self):
        codes = b.trace_codes([("private", 2)] * 49)
        self.assertEqual(codes.split(), ["x-" + b.digest("private")] * 48)
        self.assertNotIn("private", codes)

    def test_strict_fixture(self):
        row = example()
        b.validate(row)
        for loc, bad in (
            (("version",), True),
            (("extra",), "PRIVATE"),
            (("tokens",), 384),
            (("checkpoint_early_stop",), True),
            (("cases", 0, "calls", 2, "dtype"), "float32"),
            (("cases", 1, "calls", 1, "strides", 1, 0), 2),
            (("cases", 0, "pairs", 0, "order"), ["packed", "native"]),
            (("cases", 0, "pairs", 1, "rng_unchanged"), False),
            (("cases", 0, "pairs", 1, "exact"), False),
            (("cases", 0, "pairs", 0, "total_ms", "native"), 3.0),
            (("cases", 1, "pairs", 0, "wall_ms", "packed"), float("nan")),
            (("cases", 0, "medians", "wall_ms", "wins"), 0),
            (("cases", 1, "max_extra_peak_mib", "native"), 0),
            (("cases", 0, "profile", 0, "mixed_id_pair"), True),
            (("cases", 0, "profile", 0, "device_fill"), 1),
            (("cases", 0, "profile", 2, "same_gemm"), False),
            (("cases", 0, "profile", 2, "matches_inner_ids"), False),
            (("cases", 0, "profile", 1, "tile_launches"), 1),
            (("cases", 0, "profile", 2, "native_copy_us"), -1.0),
        ):
            changed = deepcopy(row)
            node = changed
            for key in loc[:-1]:
                node = node[key]
            node[loc[-1]] = bad
            with self.subTest(loc=loc), self.assertRaises(ValueError):
                b.validate(changed)

    def test_lineage_and_unequal_gemm(self):
        native, packed = [], []
        names = {"mixed": b.MIXED}
        for i in range(4):
            gemm = f"nvjet_{i // 2}"
            copy = f"direct_copy_kernel_cuda_{i // 2}"
            names.update({gemm: b.GEMM[i // 2], copy: b.COPY[i // 2]})
            for events, kernel in ((native, copy), (packed, "_bmm_pack_tile")):
                if i >= 2:
                    events.extend([("mixed", 15.0)] * 2)
                events.extend([(kernel, 16.0), (kernel, 18.0), (gemm, 56.0)])
        with patch.object(b, "digest", side_effect=lambda key: names.get(key)):
            rows = b.lineage(native, packed)
            self.assertTrue(all(r["matches_inner_ids"] for r in rows))
            self.assertTrue(all(r["native_copy_us"] == 34.0 for r in rows))
        # Different demangling is allowed but cannot count as a symbol match.
        self.assertFalse(any(r["matches_inner_ids"] for r in b.lineage(native, packed)))
        fill = ("Memset (Device)", 123.0)
        n = [*native[:-1], fill, native[-1]]
        p = [*packed[:-1], fill, packed[-1]]
        row = b.lineage(n, p)[-1]
        self.assertTrue(row["device_fill"])
        self.assertEqual((row["native_copy_us"], row["packed_copy_us"]), (34, 34))
        with self.assertRaises(ValueError):
            b.lineage(n, packed)
        with self.assertRaises(ValueError):
            b.lineage([*n[:-1], fill, n[-1]], [*p[:-1], fill, p[-1]])
        for change in (
            [*packed[:-1], ("nvjet_changed", 51.0)],
            [*packed[:-2], ("other", 12.0), packed[-1]],
            packed[3:],
        ):
            with self.assertRaises(ValueError):
                b.lineage(native, change)

    @unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
    def test_both_orientations_cpu(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        before = torch.get_rng_state()
        data = b.fixture("cpu", 8)
        original = [x.detach().clone() for x in data]
        for swapped in (False, True):
            calls = b.parity(data, swapped)
            self.assertEqual(calls, b.expected_calls(swapped, 8))
            self.assertEqual(
                [c["dtype"] for c in calls], ["float32"] * 2 + ["bfloat16"] * 2
            )
        b.same(data, original)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            b.same([torch.tensor([0.0])], [torch.tensor([-0.0])])
        with self.assertRaises(ValueError):
            b.pack(torch.zeros(128, 8, 8))
        with (
            patch.object(b, "expected_calls", return_value=[]),
            self.assertRaises(ValueError),
        ):
            b.step(data, False, "packed")

    @unittest.skipUnless(
        find_spec("torch") and find_spec("triton"), "Triton unavailable"
    )
    def test_tile_on_cpu_interpreter(self):
        import torch
        import triton

        if not triton.knobs.runtime.interpret:
            self.skipTest("Requires TRITON_INTERPRET=1")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(42)
        for axes in ((2, 0, 1), (2, 1, 0)):
            for dtype in (torch.float32, torch.bfloat16):
                n = 64
                x = torch.randn(n, n, b.C, generator=gen, dtype=dtype).permute(axes)
                out = torch.empty(x.shape, dtype=dtype)
                b.tiled_kernel()[(n * n // 32,)](
                    x, out, n, x.stride(1), x.stride(2), num_warps=4
                )
                b.same([x], [out])
