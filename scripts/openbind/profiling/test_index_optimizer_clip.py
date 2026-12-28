"""Check rescaling on actual 10011 manager code using small CPU tensors."""

import importlib.util
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rerun


@unittest.skipUnless(
    all(
        importlib.util.find_spec(k)
        for k in ("torch", "pytorch_lightning", "torchmetrics")
    ),
    "Requires the training Python packages",
)
class Clipping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from scripts.openbind.profiling import verify_grad_foreach as check

        cls.torch, cls.check = torch, check
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        relative = rerun.EXPERIMENTS["grad-foreach"]
        path = root / relative
        path.parent.mkdir(parents=True)
        shutil.copyfile(rerun.ROOT / relative, path)
        before, after = rerun.STACK_LOOP_CHANGES[relative]
        if rerun.sha(path) != before:
            raise ValueError("Unexpected baseline gradient manager")
        cls.stock = runpy.run_path(str(path))["PerSampleGradManager"]
        for layer in ("grad-foreach", "grad-runs"):
            subprocess.run(
                ["git", "apply", str(rerun.HERE / (layer + ".patch"))],
                cwd=root,
                check=True,
            )
        if rerun.sha(path) != after:
            raise ValueError("Unexpected optimizer manager")
        cls.trial = runpy.run_path(str(path))["PerSampleGradManager"]

    def compare(self, values, clipped):
        torch = self.torch

        def replay(cls):
            mdl = torch.nn.ParameterDict(
                {k: torch.nn.Parameter(torch.zeros_like(t)) for k, t in values.items()}
            )
            trainer = SimpleNamespace(global_rank=0, global_step=200)
            manager = cls(gradient_clip_val=10.0)
            manager.setup(mdl, trainer, None)
            for k, t in values.items():
                if k != "missing":
                    mdl[k].grad = t.clone()
            receipts = self.check.install(
                SimpleNamespace(grad_manager=manager), trainer
            )
            with patch.object(torch, "_foreach_mul_", wraps=torch._foreach_mul_) as mul:
                manager.clip_and_accumulate(disabled_params={"off"})
                self.assertEqual(mul.call_count, int(cls is self.trial))

            def raw(t):
                return self.check._bytes(t).clone().tolist()

            grads = {k: raw(v.grad) for k, v in mdl.items() if v.grad is not None}
            accum = {k: raw(t) for k, t in manager.grad_accumulator.items()}
            trainer.global_step += 1
            manager.reset_accumulator()
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["clipped"], clipped)
            self.assertEqual(receipts[0]["missing"], 1)
            self.assertEqual(receipts[0]["disabled"], 1)
            return grads, accum, receipts

        self.assertEqual(replay(self.stock), replay(self.trial))

    def test_threshold(self):
        torch = self.torch
        for n in (0.0, 9.999999, 10.0, 10.000001, 41.25, 194.80):
            with self.subTest(norm=n):
                self.compare(
                    dict(
                        main=torch.tensor([n, -0.0]),
                        second=torch.zeros(2, 3),
                        off=torch.tensor([1e5]),
                        missing=torch.zeros(2),
                    ),
                    int(n > 10.0),
                )

    def test_multiple_active_gradients(self):
        torch = self.torch
        self.compare(
            dict(
                main=torch.tensor([8.25, -7.75]),
                second=torch.arange(6.0).reshape(2, 3).T,
                off=torch.tensor([1e5]),
                missing=torch.zeros(2),
            ),
            1,
        )
