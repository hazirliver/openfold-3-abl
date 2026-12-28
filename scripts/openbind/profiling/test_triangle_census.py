"""Check complete wave assignment and independent kernel sum reconciliation."""

import unittest

from scripts.openbind.profiling import triangle_census as census


def call(width):
    forward = "triangle_forward_tma_kernel"
    leaf = "sr_leaf_kernel_stats" if width == 32 else "sr_leaf_kernel"
    rows = []

    def append(name, x, z=1):
        a = len(rows) * 10
        rows.append((a, a + 7, name, f"{name}<(int){width}, (bool)1>", x, z))

    append("pack_qkv_kernel", width * 2304)
    append(forward, 12, 768)
    append("triangle_delta_shadow_kernel", 294912)
    for z in (56, 56, 56, 24):
        append(leaf, 12, z)
        append("dq_dbias_finalize_kernel", 1152)
    append("sr_dq_reduce_kernel", 1152 * width)
    return rows


class Widths(unittest.TestCase):
    def test_per_call(self):
        for width in (16, 32):
            (f, x), (b, y) = census.calls(call(width))
            self.assertEqual((f, b), (width, width))
            self.assertEqual(x, dict(pack=7, forward=7))
            self.assertEqual(y, dict(delta=7, leaf=28, bias=28, dq=7))

    def test_reject_truncation_and_cross_width(self):
        rows = call(16)
        for altered in (
            rows[:-1],
            rows[1:],
            rows[:3] + rows[4:],
            [call(32)[0]] + rows[1:],
            rows[:-1] + [call(32)[-1]],
            rows[:3] + [call(32)[3]] + rows[4:],
            rows[:1] + [(*rows[1][:3], "unknown", 12, 768)] + rows[2:],
        ):
            with self.assertRaises(ValueError):
                list(census.calls(altered))

    def test_per_update(self):
        arm = dict(
            job=10324,
            ranks=[
                [dict(step=i, recycles=i % 4) for i in range(201, 401)]
                for _ in range(8)
            ],
        )
        names = {
            phase: "turbopairformer_" + name for name, phase in census.STAGES.items()
        }
        windows = []
        rows = []
        for rank in range(8):
            raw = {}
            for width, n in (("16", 16), ("32", 104)):
                raw[width] = dict(
                    forwards=2 * n,
                    backwards=n,
                    pack=n * 2,
                    forward=n * 2,
                    leaf=n * 4,
                    bias=n * 4,
                    delta=n,
                    dq=n,
                )
            rows.append(dict(rank=rank, step=232, widths=raw))
            windows.append(
                dict(
                    rank=rank,
                    first=232,
                    last=232,
                    top_kernel_ns={
                        name: sum(t[stage] for t in raw.values())
                        for stage, name in names.items()
                    },
                )
            )
        summary = census.summarize(rows, arm, windows)
        self.assertEqual(summary["widths"]["16"]["stages"]["forward"]["calls"], 256)
        self.assertAlmostEqual(summary["widths"]["32"]["backward_ms"], 1040 / 1e6)
        windows[-1]["top_kernel_ns"][names["pack"]] += 1
        with self.assertRaisesRegex(ValueError, "CUPTI"):
            census.summarize(rows, arm, windows)
