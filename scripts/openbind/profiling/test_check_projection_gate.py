"""Projection timing receipts revalidated without GPU libraries."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import check_projection_gate as bench
from scripts.openbind.profiling.test_projection_power import example as sustained


def example(*, mismatch=False, lose=False):
    arms, comparisons = {}, {}
    for i, name in enumerate(bench.NAMES):
        failure = bool(i and mismatch)
        arms[name] = dict(
            kernel=None
            if not i
            else bench.evidence(name, dict(registers=127, shared_bytes=49152)),
            setup_ms=3.3,
            scratch_mib=0 if i else 1152,
            mismatches=[int(failure), 0],
            max_abs=[0.03125 if failure else 0.0, 0.0],
            exact=not failure,
            checks_per_input=13 if i else 49,
        )
        if i:
            pairs = [
                dict(
                    **bench.schedule(name, j),
                    ms={"control": 1.4, name: (1.6 if lose else 0.5) + 0.1 * i},
                )
                for j in range(24)
            ]
            comparisons[name] = dict(
                pairs=pairs, summary=bench.compare(name, arms, pairs)
            )
    selected = bench.winner(comparisons)
    return dict(
        **bench.metadata(),
        arms=arms,
        comparisons=comparisons,
        selected=selected,
        sustained=sustained() if selected else None,
        power_outputs_exact=True if selected else None,
    )


class TestProjectionGate(unittest.TestCase):
    def test_power_selection(self):
        row = example()
        self.assertIs(bench.validate(row), row)
        self.assertEqual(row["selected"], "m64n32k128")
        self.assertEqual(row["comparisons"][row["selected"]]["summary"]["wins"], 20)
        for mismatch, lose in ((True, False), (False, True)):
            row = example(mismatch=mismatch, lose=lose)
            self.assertIsNone(bench.validate(row)["selected"])
            self.assertIsNone(row["sustained"])
            if mismatch:
                self.assertIsNone(row["comparisons"]["m64n32k128"]["summary"])
            row["sustained"] = sustained()
            with self.assertRaises(ValueError):
                bench.validate(row)

    def test_assembly_proof(self):
        name = "m64n64k32"
        good = example()["arms"][name]["kernel"]
        for k, v in (
            ("ptx_wgmma", 2),
            ("sass_hgmma", 0),
            ("async_copy", False),
            ("tile", [64, 32, 32]),
            ("spills", 1),
            ("local_ops", 1),
            ("registers", 256),
            ("shared_bytes", 0),
        ):
            with self.subTest(k):
                row = example()
                row["arms"][name]["kernel"] = good | {k: v}
                with self.assertRaises(ValueError):
                    bench.validate(row)

    def test_timings(self):
        first = bench.NAMES[1]
        second = bench.NAMES[2]
        for mutate in (
            lambda r: r["arms"]["control"].update(exact=False, mismatches=[1, 1]),
            lambda r: r["arms"][second].update(checks_per_input=12),
            lambda r: r["arms"][first].update(mismatches=[1, 1]),
            lambda r: r["comparisons"][first]["pairs"].reverse(),
            lambda r: r["comparisons"][first]["pairs"].pop(),
            lambda r: r["comparisons"][first]["pairs"][0]["ms"].update(
                control=float("nan")
            ),
            lambda r: r["comparisons"][second]["summary"].update(wins=21),
            lambda r: r.update(selected=second),
            lambda r: r.update(sustained=None),
            lambda r: r.update(rng_equal=1),
            lambda r: r.update(power_outputs_exact=False),
            lambda r: r["sustained"].update(speedup=8.5),
        ):
            row = example()
            mutate(row)
            with self.assertRaises(ValueError):
                bench.validate(row)

    def test_missing_hgmma(self):
        import sys
        from types import SimpleNamespace

        variant = bench.NAMES[1]
        kernel = SimpleNamespace(
            n_regs=72,
            n_spills=0,
            metadata=SimpleNamespace(shared=30000),
            asm={
                "ptx": "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " * 16,
                "cubin": b"fake",
            },
        )
        stub = SimpleNamespace(path_to_cuobjdump=lambda: "cuobjdump")
        with (
            patch.dict(sys.modules, {"triton.tools.disasm": stub}),
            patch.object(bench.subprocess, "check_output") as dump,
        ):
            dump.return_value = "HGMMA " * 16
            self.assertEqual(bench.assembly(kernel, variant)["sass_hgmma"], 16)
            for asm in ("HMMA " * 16, "HGMMA " * 16 + "STL "):
                dump.return_value = asm
                with self.assertRaises(ValueError):
                    bench.assembly(kernel, variant)
