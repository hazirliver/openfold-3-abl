"""Exercise first-forward capture on small CPU tensors only."""

import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from scripts.openbind.profiling import rank_clock_boundary as boundary
from scripts.openbind.profiling import rank_clock_state as state


def example(atoms=7):
    sizes = [
        atoms * 128,
        atoms * 384,
        384**2,
        384 * 449,
        384**2,
        atoms * 3,
        32,
        atoms * 32 * 3,
        1,
    ]
    return {
        name: dict(sha256=f"{i:064x}", tensors=1, nbytes=4 * size)
        for i, (name, size) in enumerate(zip(boundary.KEYS, sizes, strict=True))
    }


class ReceiptTests(unittest.TestCase):
    def test_standard_library(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "from scripts.openbind.profiling import rank_clock_boundary as b;"
                "import json,sys; b.validate(json.load(sys.stdin));"
                "assert not {'torch','numpy','openfold3'}.intersection(sys.modules)",
            ],
            input=json.dumps(example()),
            text=True,
            check=True,
        )

    def test_validation(self):
        row = example()
        self.assertIs(boundary.validate(row), row)
        for key in boundary.KEYS:
            for fields in (
                {"tensors": True},
                {"tensors": 2},
                {"nbytes": row[key]["nbytes"] + 4},
                {"nbytes": True},
                {"sha256": "G" * 64},
                {"sha256": "a" * 63},
                {"extra": 1},
            ):
                with (
                    self.subTest(key=key, fields=fields),
                    self.assertRaises(ValueError),
                ):
                    boundary.validate(row | {key: row[key] | fields})
        for bad in (
            None,
            [],
            row | {"extra": 1},
            row | {"rollout": example(8)["rollout"]},
            {k: v for k, v in row.items() if k != "loss"},
        ):
            with self.assertRaises(ValueError):
                boundary.validate(bad)


def fixture(torch, fault=None):
    from torch.utils.checkpoint import checkpoint

    nn = torch.nn
    seen = {}

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_q = nn.Sequential(nn.Linear(128, 384), nn.ReLU())

        def forward(self, x):
            seen["linear_q_input"] = x
            y = self.linear_q(x)
            seen["linear_q"] = y
            if fault == "duplicate":
                self.linear_q(x)
            result = y.mean(dim=1, keepdim=True).expand(-1, 384, -1)
            seen["encoder"] = result
            if fault == "mutate":
                y.detach().add_(1)
            return result, x.clone() if fault == "alias" else x, None, None

    class Embedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.atom_attn_enc = Encoder()

        def forward(self, x):
            y = self.atom_attn_enc(x)[0]
            z = torch.cat((y, y[:, :, :65]), dim=-1)
            seen["embedding"] = z
            return z, None, None

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_embedder = Embedder()

        def forward(self, batch):
            embedded = checkpoint(self.input_embedder, batch["x"], use_reentrant=False)[
                0
            ]
            if fault == "abort":
                raise RuntimeError("stop")
            n = batch["x"].shape[1]
            s = embedded.unsqueeze(1)[..., :384]
            r = s.detach()[:, :, :n, :3]
            t = torch.ones(1, 32)
            d = r.expand(-1, 32, -1, -1) + t[:, :, None, None]
            seen.update(trunk=s, rollout=r, noise=t, diffusion=d)
            return batch, dict(
                si_trunk=s,
                atom_positions_predicted=r,
                noise_level=t.double() if fault == "dtype" else t,
                atom_positions_diffusion=d[:, :31] if fault == "shape" else d,
            )

    class Loss(nn.Module):
        def forward(self, batch, output, _return_breakdown=True):
            assert _return_breakdown
            loss = output["si_trunk"].mean()
            if fault == "change":
                output["si_trunk"] = output["si_trunk"].clone()
            seen["loss"] = loss
            return loss, {"loss": loss.detach().clone()}

    module = SimpleNamespace(
        model=Model(),
        loss=Loss(),
        device=torch.device("cpu"),
        global_step=5,
        training=True,
    )
    batch = dict(
        atom_mask=torch.ones(1, 7),
        token_mask=torch.ones(1, 384),
        x=torch.randn(1, 7, 128, requires_grad=True),
    )
    return module, batch, seen


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires CPU PyTorch")
class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch

    def clean(self, module):
        for layer in (*module.model.modules(), module.loss):
            self.assertFalse(layer._forward_pre_hooks)
            self.assertFalse(layer._forward_hooks)

    def test_first_pass_and_backward(self):
        torch = self.torch
        module, batch, seen = fixture(torch)
        observed = []

        def fingerprint(view):
            self.assertIn("loss", seen)
            self.clean(module)
            self.assertFalse(view.requires_grad)
            name = boundary.KEYS[len(observed)]
            self.assertEqual(view.data_ptr(), seen[name].data_ptr())
            observed.append(name)
            return state.fingerprint(view)

        def run():
            loss = module.loss(*module.model(batch), _return_breakdown=True)[0]
            loss.backward()
            return [
                loss.detach(),
                batch["x"].grad,
                *(p.grad for p in module.model.parameters()),
            ]

        reference = run()
        module.model.zero_grad(set_to_none=True)
        batch["x"].grad = None
        seen.clear()
        rng = torch.get_rng_state()
        with boundary.observe(
            module, SimpleNamespace(fingerprint=fingerprint)
        ) as probe:
            actual = run()
            self.clean(module)
            self.assertEqual(tuple(observed), boundary.KEYS)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for a, b in zip(reference, actual, strict=True):
                self.assertTrue(torch.equal(a, b))
            expected = {k: state.fingerprint(seen[k].detach()) for k in boundary.KEYS}
            with self.assertRaises(ValueError):
                probe.result()
            module.global_step = 6
            batch["x"].detach().add_(1)
            run()
            self.assertEqual(tuple(observed), boundary.KEYS)
        self.assertEqual(probe.result(), expected)
        self.clean(module)

    def test_reject_and_remove(self):
        for fault in (
            "step",
            "mode",
            "tokens",
            "count",
            "duplicate",
            "mutate",
            "alias",
            "shape",
            "dtype",
            "change",
            "no_loss",
            "incomplete",
        ):
            module, batch, _ = fixture(self.torch, fault)
            if fault == "step":
                module.global_step = 6
            if fault == "mode":
                module.model.eval()
            if fault == "tokens":
                batch["token_mask"] = self.torch.ones(1, 383)
            if fault == "count":
                batch["atom_mask"] = self.torch.ones(1, 8)
            with (
                self.subTest(fault=fault),
                self.assertRaises(ValueError),
                boundary.observe(module, state) as probe,
            ):
                if fault != "incomplete":
                    result = module.model(batch)
                    if fault != "no_loss":
                        module.loss(*result)
            self.clean(module)
            with self.assertRaises(ValueError):
                probe.result()

    def test_abort_and_hash_failure(self):
        def stop(view):
            raise RuntimeError("stop")

        for fault in ("abort", "hash"):
            module, batch, _ = fixture(self.torch, fault)
            with (
                self.assertRaisesRegex(RuntimeError, "stop"),
                boundary.observe(module, SimpleNamespace(fingerprint=stop)) as probe,
            ):
                module.loss(*module.model(batch))
            self.clean(module)
            with self.assertRaises(ValueError):
                probe.result()

    def test_mutation_during_fingerprinting(self):
        module, batch, _ = fixture(self.torch)

        def bad(view):
            fp = state.fingerprint(view)
            if view.ndim == 0:
                view.add_(0)
            return fp

        with (
            self.assertRaises(ValueError),
            boundary.observe(module, SimpleNamespace(fingerprint=bad)),
        ):
            module.loss(*module.model(batch))
        self.clean(module)
