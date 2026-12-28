"""Guard the live prefix, layout and paired source comparison."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import collect, rerun, suite
from scripts.openbind.profiling import verify_bias_copy as probe


class BiasCopyTest(unittest.TestCase):
    def test_coverage(self):
        rows = [
            dict(rank=7, step=i, forward=24, recompute=24, exact=48)
            for i in range(201, 206)
        ]
        probe.validate(rows, 7)
        for bad in [rows[:-1], rows[::-1], rows + rows]:
            with self.assertRaises(ValueError):
                probe.validate(bad, 7)
        for key in rows[0]:
            with self.assertRaises(ValueError):
                probe.validate([dict(rows[0], **{key: 0}), *rows[1:]], 7)

    def test_prepare(self):
        args = dict(
            crop=768,
            experiment="bias-copy",
            shared_prefetch=8,
            candidate="turbo",
            turbo_runtime=8399,
            matched_screen=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for change in (
                dict(crop=640),
                dict(shared_readinto=True),
                dict(candidate="cueq"),
                dict(shared_prefetch=4),
                dict(expected=(rerun.NORM_CALL,)),
            ):
                with self.assertRaises(ValueError):
                    rerun.prepare(root, "suite", rerun.BASE, 1, **{**args, **change})
            plan = rerun.prepare(root, "suite", rerun.BASE, 1, **args)
            plan.update(nodes=1, per_node=8, train_seed=42)
            collect.check_sources(root, plan)
            self.assertEqual(suite.arm_labels(plan)["turbo"], "Hybrid attention")
            calls = dict(
                turbo_attention=360,
                turbo_trimul=360,
                turbo_trimul_fallback=16,
                _cueq_triangle_attn=16,
            )
            suite.check_hybrid(plan, "turbo", calls)
            suite.check_hybrid(plan, "native", {})
            for n in (0, 24, 47, 48, 49):
                counted = {**calls, rerun.BIAS_CALL: n}
                if n == 48:
                    suite.check_hybrid(plan, "candidate", counted)
                else:
                    with self.assertRaises(ValueError):
                        suite.check_hybrid(plan, "candidate", counted)
                if n:
                    with self.assertRaises(ValueError):
                        suite.check_hybrid(plan, "turbo", counted)
            for field in ("bias_copy_sha256", "hybrid_sha256", "bias_observer_sha256"):
                with self.assertRaises(ValueError):
                    collect.check_sources(root, {**plan, field: "0" * 64})


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs Torch")
class CopyObserverTest(unittest.TestCase):
    def test_bytes(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        src = torch.zeros(1, 1, 768, 768, 16, requires_grad=True).permute(0, 1, 4, 2, 3)
        copied = src.contiguous()
        probe.check_copy(src, copied)
        with torch.no_grad():
            copied[0, 0, 3, 0, 5] = -0.0
        self.assertTrue(torch.equal(src, copied))
        for bad in (src, copied, copied.detach(), copied[:, :, :1]):
            with self.assertRaises(ValueError):
                probe.check_copy(src, bad)

    def test_checkpoint_and_cleanup(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        def copy(obj):
            return obj.tensor.clone()

        module = SimpleNamespace(_copy_bias=copy)
        observer = probe.Observer(module, 3)
        self.addCleanup(observer.remove)

        def layer(t):
            return module._copy_bias(SimpleNamespace(tensor=t, is_cuda=True)).sin()

        t = torch.ones(2, requires_grad=True)
        with patch.object(probe, "check_copy") as check:
            checkpoint(layer, t, use_reentrant=False).sum().backward()
            self.assertEqual(check.call_count, 2)
        self.assertEqual(
            observer.finish_step(201),
            dict(rank=3, step=201, forward=1, recompute=1, exact=2),
        )
        self.assertEqual(observer.finish_step(202)["exact"], 0)
        with self.assertRaises(ValueError):
            module._copy_bias(t)
        observer.remove()
        self.assertIs(module._copy_bias, copy)
