"""Offline shape attribution, coverage checks and optional archive checks."""

import json
import unittest

from scripts.openbind.profiling import shape_census as sc


def example():
    """Vary both the pass count and per-product time across the five steps."""
    trace = dict(rank=0, requested_steps=[233, 237], windows={})
    profile = {}
    for step, passes in enumerate([1, 4, 2, 3, 3], 233):
        host, stacks = {}, []
        for family, n in sc.BLOCKS.items():
            host[family] = dict(calls=passes)
            for site, leaves in sc.mapping(384).items():
                tag = f"{family}.blocks.*.pair_stack.{site}"
                host[tag] = dict(calls=n * (passes + 1))
                for phase, times in (
                    ("no_grad", passes - 1),
                    ("grad", 1),
                    ("recompute", 1),
                ):
                    if not times:
                        continue
                    path = [phase]
                    if phase != "recompute":
                        path.extend(["run_trunk", family])
                    path.append(tag)
                    if site.startswith("tri_mul"):
                        path.append("_cueq_triangle_mult")
                    for name, _, count in leaves:
                        stacks.append(
                            ([*path, "Kernel", name], n * count * times * passes * 1000)
                        )
        # Leave unrelated kernels in total time only.
        stacks.append((["Unrelated", "Kernel", sc.EXPAND], 500000))
        profile[str(step)] = dict(wall=100000000, stacks=stacks)
        trace["windows"][str(step)] = dict(
            host=host, wall_ms=100, gpu_work_ms=sum(t for _, t in stacks) / 1e6
        )
    return trace, profile


class TestCensus(unittest.TestCase):
    def test_weighted_means_and_exclusions(self):
        result = sc.census("S01", *example())
        self.assertEqual(result["unassigned"], ["add_384"])
        self.assertEqual(result["inferred_replays"], 5)
        for name, factor in (
            ("mm_384_128_128", 10),
            ("mm_384_128_512", 2),
            ("mm_384_512_128", 1),
            ("bmm_384", 2),
        ):
            row = result["shapes"][name]
            self.assertEqual(row["estimated_products"], 52 * 18 * factor)
            self.assertEqual(row["step_mean_us_range"], [1, 4])
            self.assertAlmostEqual(
                row["estimated_us_per_product"], (2 + 20 + 6 + 12 + 12) / 18
            )
            self.assertAlmostEqual(
                row["observed_scoped_ms_per_update"], 52 * 52 * factor / 5000
            )

    def test_reject_bad_coverage(self):
        for issue in (
            "wrong_site",
            "wrong_recycles",
            "missing_leaf",
            "wrong_sum",
            "missing_step",
        ):
            trace, gpu = example()
            window = trace["windows"]["233"]
            if issue == "wrong_site":
                window["host"]["msa_module.blocks.*.pair_stack.tri_mul_out"][
                    "calls"
                ] -= 1
            elif issue == "wrong_recycles":
                window["host"]["pairformer_stack"]["calls"] = 2
            elif issue == "missing_leaf":
                gpu["233"]["stacks"][0][0][-1] = "different_kernel"
            elif issue == "wrong_sum":
                window["gpu_work_ms"] += 1
            else:
                del gpu["236"]
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                sc.census("S01", trace, gpu)

    @unittest.skipUnless((sc.EXPORTS / "gpu/S05.json").is_file(), "Archive unavailable")
    def test_archive(self):
        for case, n in sc.CROPS.items():
            trace = json.loads((sc.EXPORTS / f"{case}.json").read_text())
            gpu = json.loads((sc.EXPORTS / f"gpu/{case}.json").read_text())
            result = sc.census(case, trace, gpu)
            self.assertEqual(result["observed_forward_passes"], [1, 4, 2, 3, 3])
            self.assertEqual(
                result["shapes"][f"mm_{n}_512_128"]["estimated_products"], 936
            )
            self.assertEqual(len(result["shapes"]), 4)

    @unittest.skipUnless(sc.RAW.is_file(), "Native 384 trace unavailable")
    def test_native_order(self):
        check = sc.native_check()
        self.assertEqual(check["transition_scopes"], 936)
        self.assertTrue(check["order_verified"])
        self.assertEqual(len(check["median_projection_us"]), 3)


if __name__ == "__main__":
    unittest.main()
