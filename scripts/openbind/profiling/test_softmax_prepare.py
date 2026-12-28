"""Private smoke staging, receipt validation and tiny CPU checkpoint replay."""

import inspect
import json
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import rerun, softmax_prepare, verify_adds_control
from scripts.openbind.profiling import test_adds_probe as adds
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_residual_probe import _KernelProbe


def exercise():
    """Run real checkpointed math with CPU substitutes for the CUDA entry points."""
    import runpy
    import sys
    from pathlib import Path
    from unittest.mock import patch

    import torch
    from torch.utils.checkpoint import checkpoint

    from scripts.openbind.profiling import bias_softmax as kernel
    from scripts.openbind.profiling import verify_adds_control as control

    for mod in (kernel, control, control.trial):
        assert Path(mod.__file__).is_relative_to(Path.cwd() / "candidate/src")
    fixture = runpy.run_path(sys.argv[1])["CaptureTests"]()
    fixture.setUp()
    visits = []
    build = {
        name: dict(
            sm=90,
            threads=128,
            registers=80,
            local_bytes=0,
            shared_bytes=12288 if name == "strided" else 0,
        )
        for name in kernel.KERNELS
    }

    def backward():
        ys = tuple(
            checkpoint(fixture.attention, *fixture.inputs, use_reentrant=False)
            for _ in range(24)
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            grads = torch.autograd.grad(ys, fixture.inputs, (fixture.dy,) * 24)
        return (*ys, *grads)

    def launch(which, x, y, z=None):
        visits.append(which)
        assert fixture.module._attention is fixture.original
        assert not torch.is_grad_enabled()
        if which in (0, 1):
            assert not torch.is_autocast_enabled("cpu")
            assert not z.is_contiguous()
            result = torch.softmax((x + y) + z, dim=-1)
            if failure == "probabilities":
                result[..., 1] = -0.0
            return result
        assert which == 2 and torch.is_autocast_enabled("cpu")
        dx = torch.ops.aten._softmax_backward_data.default(y, x, -1, x.dtype)
        if failure == "gradient":
            dx[..., 0] += 1
        return dx

    def forward(x, mask, bias):
        return kernel._launch(1 if failure == "packed" else 0, x, mask, bias)

    def vjp(prob, dy):
        return kernel._launch(2, prob, dy.contiguous())

    try:
        expected = backward()
        state = torch.get_rng_state()
        with (
            patch.object(kernel, "_forward", forward),
            patch.object(kernel, "_backward", vjp),
            patch.object(kernel, "_launch", launch),
            patch.object(kernel, "build", lambda: build),
        ):
            for failure in ("", "packed", "gradient", "probabilities", "live", "spill"):
                visits.clear()
                tracker = control._Control(fixture.tracker())
                actual = backward()
                assert not visits
                for a, b in zip(expected, actual, strict=True):
                    control.trial._equal(a.detach(), b, "unchanged live path")
                for sample in tracker.tracker.samples.values():
                    assert not sample.probabilities.requires_grad
                    assert sample.probabilities.grad_fn is None
                    control.trial._equal(fixture.dy, sample.grads["upstream"], "dy")
                if failure == "live":
                    tracker.tracker.samples[1].probabilities.zero_()
                if failure == "spill":
                    build["backward"]["local_bytes"] = 4
                if failure:
                    with fixture.assertRaises(ValueError):
                        tracker.close()
                else:
                    proof = tracker.close()
                    assert proof["version"] == 2
                    assert proof["eligible"] == 1
                    assert proof["softmax"] == control.SOFTMAX
                    assert visits == [0, 2, 0, 2]
                    assert proof["comparisons"]["disabled_live"]["q"]["values"] > 0
                assert not tracker.tracker.samples and not tracker.tracker.handles
                assert fixture.module._attention is fixture.original
                assert fixture.module.softmax_no_cast is fixture.softmax
                assert torch.equal(torch.get_rng_state(), state)
                assert kernel._launch is launch
    finally:
        fixture.doCleanups()


class SoftmaxSmoke(unittest.TestCase):
    settings = adds.AddsControlTest.settings
    label = "adds"
    check = _KernelProbe.check

    @staticmethod
    def receipts(rank):
        rows = adds.AddsControlTest.receipts(rank)
        for row in rows:
            row["proof"].update(version=2, softmax=softmax_prepare.COUNTS.copy())
        return rows

    @classmethod
    def setUpClass(cls):
        prepare = rerun.prepare

        def stage(root, *args, **kwargs):
            plan = prepare(root, *args, **kwargs)
            cls.original = json.loads(json.dumps(plan))
            return softmax_prepare.adapt(root, plan)

        with patch.object(rerun, "prepare", stage):
            _KernelProbe.setUpClass.__func__(cls)

    def test_cli(self):
        cmd = [*adds.AddsControlTest.command, "--candidate-smoke", "--softmax-check"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(plan["stop"], 205)
        for flag in ("--candidate-smoke", "--adds-control", "--adds-check"):
            bad = cmd.copy()
            bad.remove(flag)
            with self.subTest(flag=flag):
                self.assertNotEqual(
                    subprocess.run(bad, capture_output=True).returncode, 0
                )

    def test_pins(self):
        rerun.validate_adds(self.original)
        with self.assertRaises(ValueError):
            rerun.validate_adds(self.plan)
        self.assertEqual(self.plan["changes"], self.original["changes"])
        softmax_prepare.graph_depth.sources(self.root, self.plan)
        for side in ("baseline", "candidate"):
            tools = self.root / side / "src" / softmax_prepare.TOOLS
            for key, (name, sha) in (
                rerun.adds_helpers(True) | softmax_prepare.PINS
            ).items():
                self.assertEqual(self.plan[key + "_sha256"], sha)
                self.assertEqual(rerun.sha(tools / name), sha)
            for name in ("prefix.py", "trace_rank.py", "suite.py", "launch.sh"):
                self.assertEqual(rerun.sha(tools / name), rerun.sha(rerun.HERE / name))
        for name, sha in rerun.adds_helpers(True).values():
            self.assertEqual(rerun.sha(rerun.HERE / name), sha)
        tools = self.root / "candidate/src" / softmax_prepare.TOOLS
        with replaced(
            tools / "bias_softmax.py", "constexpr int N = 768", "constexpr int N = 384"
        ):
            self.check(valid=False)
        for key in softmax_prepare.PINS:
            with replaced(
                self.root / "plan.json", self.plan[key + "_sha256"], "a" * 64
            ):
                self.check(valid=False)

    def test_proofs(self):
        self.check()
        with self.assertRaises(ValueError):
            verify_adds_control.validate(self.receipts(7)[0]["proof"])
        for field, n in softmax_prepare.COUNTS.items():
            with (
                self.subTest(field=field),
                replaced(self.proof, f'"{field}": {n}', f'"{field}": 0'),
            ):
                self.check(valid=False)
        for field, before, after in (
            ("eligible", 1, 0),
            ("enabled", 1, 0),
            ("dtype", 2, 1),
            ("version", 2, 1),
        ):
            with replaced(self.proof, f'"{field}": {before}', f'"{field}": {after}'):
                self.check(valid=False)
        with replaced(
            self.proof,
            self.proof.read_text(),
            json.dumps(adds.AddsControlTest.receipts(7)),
        ):
            self.check(valid=False)

    @unittest.skipUnless(find_spec("torch"), "CPU rehearsal needs PyTorch")
    def test_checkpoint(self):
        result = subprocess.run(
            [sys.executable, "-B", "-", rerun.HERE / "test_verify_bias_adds.py"],
            input=inspect.getsource(exercise) + "\nexercise()\n",
            cwd=self.root,
            env=dict(
                os.environ,
                PYTHONPATH=str(self.root / "candidate/src"),
                CUDA_VISIBLE_DEVICES="",
            ),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
