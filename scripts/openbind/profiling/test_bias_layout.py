"""Offline schema and small CPU parity tests for the bias-layout probe."""

import importlib.util
import json
import unittest

from scripts.openbind.profiling import check_bias_layout as probe


def example(tokens=768):
    """Synthetic H100 receipt with slow warmups and unequal paired timings."""
    pairs = []
    for i in range(14):
        cold = 80.0 if i < 2 else 0.0
        a, b = ((9.0, 8.0), (12.0, 7.0), (14.0, 13.0))[i % 3]
        fwd = dict(strided=a + cold, contiguous=b)
        bwd = dict(strided=15.0, contiguous=14.0)
        total = {k: fwd[k] + bwd[k] for k in fwd}
        pairs.append(
            dict(
                order=list(fwd) if i % 2 == 0 else list(reversed(fwd)),
                warmup=i < 2,
                exact=True,
                rng_equal=True,
                add_ms=dict(strided=4.0, contiguous=1.0),
                forward_ms=fwd,
                backward_ms=bwd,
                block_ms=total,
                wall_ms={k: v + 0.25 for k, v in total.items()},
                extra_peak_mib=dict(strided=5200.0, contiguous=5236.0),
            )
        )
    return dict(
        **probe.metadata(tokens),
        torch="2.10.0+cu128",
        matmul="high",
        checks=dict(
            calls=dict(strided=2, contiguous=2),
            inputs_unchanged=True,
            rng_equal=True,
            exact=True,
            finite=True,
            errors={k: dict(max_abs=0.0, relative_l2=0.0) for k in probe.VALUES},
        ),
        pairs=pairs,
        **probe.summary(pairs),
    )


class BiasLayoutTest(unittest.TestCase):
    def test_receipts_and_paired_medians(self):
        for tokens in (384, 640, 768):
            report = json.loads(json.dumps(example(tokens)))
            probe.validate(report, tokens)
            self.assertEqual(report["layout"]["qkv_shape"], [1, 32, 16, tokens, 48])
            self.assertEqual(
                report["layout"]["scores_shape"], [1, 32, 16, tokens, tokens]
            )
            self.assertEqual(report["layout"]["bias_shape"], [1, 1, 16, tokens, tokens])
            strides = report["layout"]["bias_stride"]
            self.assertEqual(strides["strided"][-3:], [1, 16 * tokens, 16])
            self.assertEqual(strides["contiguous"][-3:], [tokens**2, tokens, 1])
            self.assertEqual(report["wins"]["block_ms"], 12)
            self.assertEqual(
                report["median_ms"]["block_ms"], dict(strided=27.0, contiguous=22.0)
            )
            self.assertEqual(report["median_paired_saved_ms"]["block_ms"], 2.0)
            self.assertEqual(report["median_paired_saved_ms"]["add_ms"], 3.0)

    def test_regression_is_valid_timing_evidence(self):
        report = example()
        for pair in report["pairs"]:
            pair["add_ms"]["contiguous"] = 6.0
        report.update(probe.summary(report["pairs"]))
        probe.validate(report, 768)
        self.assertEqual(report["wins"]["add_ms"], 0)
        self.assertEqual(report["median_paired_saved_ms"]["add_ms"], -2.0)

    def test_reject_inconsistent_fields(self):
        for path, changed in (
            (("tokens",), 640),
            (("device",), "other"),
            (("layout", "bias_stride", "strided", 4), 1),
            (("layout", "scores_shape", 0), True),
            (("checks", "calls", "contiguous"), 1),
            (("checks", "inputs_unchanged"), False),
            (("checks", "rng_equal"), 1),
            (("checks", "finite"), False),
            (("checks", "errors", "grad_pair_weight", "max_abs"), 1e-7),
            (("checks", "errors", "bias_grad", "relative_l2"), float("inf")),
            (("pairs", 0, "warmup"), False),
            (("pairs", 2, "order"), ["contiguous", "strided"]),
            (("pairs", 5, "block_ms", "contiguous"), 11.0),
            (("pairs", 7, "extra_peak_mib", "strided"), 600000.0),
            (("pairs", 9, "wall_ms", "contiguous"), True),
            (("pairs", 11, "add_ms", "strided"), float("nan")),
            (("pairs", 12, "exact"), False),
            (("pairs", 13, "extra"), 1),
            (("median_paired_saved_ms", "block_ms"), 5.0),
            (("wins", "add_ms"), 11),
            (("private",), "unknown"),
        ):
            with self.subTest(path=path):
                report = example()
                value = report
                for key in path[:-1]:
                    value = value[key]
                value[path[-1]] = changed
                with self.assertRaises(ValueError):
                    probe.validate(report, 768)
        report = example()
        report["pairs"].pop()
        with self.assertRaises(ValueError):
            probe.validate(report, 768)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class CpuTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_checkpoint_grads_and_rng(self):
        start = probe.state(False)
        result = probe.run()
        probe.same(start, probe.state(False))
        checks = result["checks"]
        self.assertNotIn("pairs", result)
        self.assertEqual(checks["calls"], dict(strided=2, contiguous=2))
        self.assertTrue(checks["inputs_unchanged"] and checks["rng_equal"])
        for key in (
            "add",
            "output",
            "bias_grad",
            "grad_pair",
            "grad_pair_weight",
            "grad_input",
            "grad_q",
            "grad_q_bias",
            "grad_k",
            "grad_v",
            "grad_gate",
            "grad_out",
        ):
            self.assertEqual(checks["errors"][key], dict(max_abs=0.0, relative_l2=0.0))

    def test_copy_inside_add_and_mismatch_guards(self):
        import torch

        meta = probe.metadata(13, False)
        inputs, mask, _ = probe.fixture(meta)
        with torch.no_grad():
            scores, view, _ = probe.prepare(inputs, mask, "strided", meta, True)
            _, packed, _ = probe.prepare(inputs, mask, "contiguous", meta, True)
            self.assertFalse(view.is_contiguous())
            self.assertTrue(packed.is_contiguous())
            expected = scores + view
            for arm in probe.ARMS:
                self.assertTrue(torch.equal(probe.add(scores, view, arm), expected))
            meta["layout"]["bias_stride"]["strided"][-1] = 1
            with self.assertRaises(ValueError):
                probe.prepare(inputs, mask, "strided", meta, True)
        for a, b in ((1.0, 2.0), (0.0, 0.0), (float("inf"), float("inf"))):
            with self.assertRaises(ValueError):
                probe.compare(torch.tensor([a]), torch.tensor([b]))


if __name__ == "__main__":
    unittest.main()
