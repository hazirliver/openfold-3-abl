"""Only the compiled loss delta may differ within this hybrid timing pair."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import collect, rerun, suite


class StackCompileTests(unittest.TestCase):
    args = dict(
        experiment="stack-compile",
        candidate_name="stack-compile",
        crop=768,
        candidate="turbo",
        turbo_runtime=8399,
        shared_prefetch=8,
        matched_screen=True,
    )

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for invalid in (
                dict(crop=640),
                dict(candidate="cueq"),
                dict(shared_prefetch=12),
                dict(expected=[rerun.NORM_CALL, rerun.GRAD_CALL]),
                dict(expect_compile=True),
                dict(shared_readinto=True),
                dict(turbo_runtime=8181),
            ):
                with self.subTest(invalid), self.assertRaises(ValueError):
                    rerun.prepare(
                        Path(tmp), "suite", rerun.BASE, 1, **(self.args | invalid)
                    )

    def test_staged_sources_and_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(root, "suite", rerun.BASE, 1, **self.args)
            plan.update(nodes=1, per_node=8, train_seed=42)
            collect.check_sources(root, plan)
            self.assertEqual(
                plan["changes"],
                {
                    rerun.EXPERIMENTS["loss-compile"]: [
                        rerun.CHUNK_BASE,
                        rerun.CHUNK_SOURCE,
                    ]
                },
            )
            self.assertEqual(plan["arms"], ["native", "turbo", "candidate"])
            self.assertEqual(
                plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL]
            )
            self.assertEqual(suite.arm_labels(plan)["turbo"], "Hybrid + ordered BF16")
            for field in (
                "chunk_sha256",
                "chunk_dispatch_sha256",
                "stack_norm_sha256",
                "hybrid_sha256",
                "norm_sha256",
                "direct_sha256",
                "grad_sha256",
            ):
                with self.subTest(field), self.assertRaises(ValueError):
                    collect.check_sources(root, plan | {field: "0" * 64})
            calls = {
                "turbo_attention": 360,
                "turbo_trimul": 360,
                "_cueq_triangle_attn": 16,
                "turbo_trimul_fallback": 16,
                rerun.NORM_CALL: 492,
                rerun.GRAD_CALL: 468,
            }
            native = {rerun.NORM_CALL: 0, rerun.GRAD_CALL: 0}
            for extra in ("turbo_attention", "_cueq_triangle_mult"):
                with self.assertRaises(ValueError):
                    suite.check_hybrid(plan, "native", native | {extra: 1})
            candidate = calls | {rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32}
            for arm, actual in zip(
                plan["arms"], (native, calls, candidate), strict=True
            ):
                suite.check_hybrid(plan, arm, actual)
                if arm != "candidate":
                    suite.check_chunks(plan, arm, actual, root)
                for key in (rerun.NORM_CALL, rerun.GRAD_CALL):
                    with self.assertRaises(ValueError):
                        suite.check_hybrid(
                            plan, arm, {k: v for k, v in actual.items() if k != key}
                        )
                    with self.assertRaises(ValueError):
                        suite.check_hybrid(plan, arm, actual | {key: actual[key] + 1})
            with self.assertRaises(ValueError):
                suite.check_chunks(plan, "turbo", candidate, root)
            with self.assertRaises(ValueError):
                suite.check_chunks(plan, "candidate", candidate, root)
            for rank in range(8):
                rows = [
                    dict(
                        step=step,
                        rank=rank,
                        calls=32,
                        graphs=1,
                        backend="inductor",
                        height=step * 10 + rank,
                        threads=2,
                        smoke=False,
                    )
                    for step in range(201, 401)
                ]
                path = root / f"chunk-{rank:05d}.json"
                path.write_text(json.dumps(rows))
            suite.check_chunks(plan, "candidate", candidate, root)
            for changed in (
                calls,
                candidate | {rerun.PREP_CALL: 2},
                candidate | {rerun.CHUNK_CALL: 31},
            ):
                with self.assertRaises(ValueError):
                    suite.check_chunks(plan, "candidate", changed, root)
            rows[100]["graphs"] = 2
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                suite.check_chunks(plan, "candidate", candidate, root)
