"""Keep the isolated FP32 SDPA comparison tied to its verified sources."""

import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import collect, rerun, suite


class SDPARunTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = dict(
            experiment="bias-sdpa",
            candidate="turbo",
            shared_prefetch=8,
            turbo_runtime=8399,
            matched_screen=True,
            crop=768,
        )

    def plan(self, **overrides):
        p = rerun.prepare(
            self.root, "suite", rerun.BASE, 1, **{**self.args, **overrides}
        )
        return dict(p, nodes=1, per_node=8, train_seed=42)

    def test_reject_other_layouts(self):
        for change in (
            dict(crop=640),
            dict(shared_readinto=True),
            dict(shared_prefetch=4),
            dict(candidate="cueq"),
            dict(expected=(rerun.BIAS_CALL,)),
            dict(expect_compile=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.plan(**change)

    def test_upstream_receipts_are_smoke_only(self):
        with self.assertRaises(ValueError):
            self.plan(sdpa_upstream=True)
        plan = self.plan(matched_screen=False, sdpa_upstream=True)
        plan.update(
            case="candidate-smoke",
            jobs=[["candidate", "candidate-smoke", "markers"]],
            backend="turbo",
            first=203,
            last=203,
            stop=205,
        )
        collect.check_sources(self.root, plan)
        self.assertEqual(
            rerun.sdpa_probe(plan).__name__.split(".")[-1], "verify_sdpa_upstream"
        )
        for change in (
            dict(jobs=[["candidate", "clean-1", "off"]]),
            dict(sdpa_upstream_sha256=rerun.SDPA_OBSERVER),
            dict(bias_observer_sha256=rerun.SDPA_UPSTREAM),
            dict(experiment="bias-copy"),
            dict(stop=400),
            dict(nodes=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect.check_sources(self.root, {**plan, **change})
        del plan["sdpa_upstream_sha256"]
        self.assertEqual(
            rerun.sdpa_probe(plan).__name__.split(".")[-1], "verify_bias_sdpa"
        )

    def test_isolated_change(self):
        plan = self.plan(expected=(rerun.SDPA_CALL,))
        collect.check_sources(self.root, plan)
        self.assertEqual(suite.arm_labels(plan)["turbo"], "Hybrid attention")
        for change in (
            dict(bias_copy_sha256=rerun.BIAS_COPY),
            dict(bias_sdpa_sha256=rerun.BIAS_COPY),
            dict(bias_observer_sha256=rerun.BIAS_OBSERVER),
            dict(hybrid_sha256="0" * 64),
            dict(experiment="bias-copy"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect.check_sources(self.root, {**plan, **change})
        control = dict(
            turbo_attention=360,
            turbo_trimul=360,
            turbo_trimul_fallback=16,
            _cueq_triangle_attn=16,
        )
        suite.check_hybrid(plan, "native", {})
        suite.check_hybrid(plan, "turbo", control)
        counted = {**control, rerun.SDPA_CALL: 48}
        suite.check_hybrid(plan, "candidate", counted)
        for arm, calls in (
            ("candidate", {**counted, rerun.SDPA_CALL: 47}),
            ("candidate", {**counted, rerun.SDPA_CALL: 49}),
            ("candidate", {**counted, rerun.BIAS_CALL: 1}),
            ("candidate", control),
            ("turbo", counted),
            ("native", counted),
        ):
            with self.subTest(arm=arm, calls=calls), self.assertRaises(ValueError):
                suite.check_hybrid(plan, arm, calls)
