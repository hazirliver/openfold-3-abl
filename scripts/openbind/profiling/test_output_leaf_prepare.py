"""Offline smoke staging, isolated prefix validation and CPU replay tests."""

import inspect
import json
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import output_leaf_prepare as leaf
from scripts.openbind.profiling import rerun, verify_head_joint
from scripts.openbind.profiling import test_head_probe as head
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_residual_probe import _KernelProbe


def exercise():
    """Use staged modules and a tiny CPU checkpoint fixture with real upstreams."""
    import runpy
    import sys
    from pathlib import Path
    from unittest.mock import patch

    import torch

    from scripts.openbind.profiling import (
        head_joint_replay,
        output_gate,
        output_gate_leaf,
        output_gate_vjp,
    )
    from scripts.openbind.profiling import verify_head_joint as trial

    assert Path(trial.__file__).is_relative_to(Path.cwd() / "candidate/src")
    fixture = runpy.run_path(sys.argv[1])["JointCPU"]
    cpu = fixture()
    cpu.setUp()
    launches = []

    def project(x, o, cast, out, config, gate):
        assert config == "m64n128k128" and gate is not None
        assert cast.dtype == torch.bfloat16 and not torch.is_autocast_enabled("cpu")
        gate.copy_(torch.sigmoid(torch.nn.functional.linear(x, cast)))
        out.copy_(o * gate)
        launches.append("gate")

    def vjp(dy, o, gate, da, do):
        # Exercise the custom leaf with the CPU's own sigmoid backward.
        assert not torch.is_autocast_enabled("cpu")
        da.copy_(torch.ops.aten.sigmoid_backward.default(dy * o, gate))
        do.copy_(dy * gate)
        launches.append("vjp")

    try:
        with (
            patch.object(output_gate, "SIZE", 4),
            patch.object(output_gate, "_device"),
            patch.object(output_gate, "_launch", project),
            patch.object(output_gate_vjp, "_device"),
            patch.object(output_gate_vjp, "_launch", vjp),
        ):
            layers = [cpu.run_layer(i) for i in range(112)]
            assert not launches
            result = cpu.tracker.close()
            assert launches == ["gate", "vjp"] * 3
            assert result["version"] == 2 and result["transposed_dy"] == 1
            assert (
                result["gate_calls"] == result["gate_dense"] == result["gate_vjp"] == 3
            )
            assert result["direct_dw"] == result["stock_dw"] == 18
            assert all(not layer.mha._forward_hooks for layer in layers)

            # A copy in reshape_as could otherwise hide an unexpected layout.
            other = fixture()
            other.setUp()
            cpu.addCleanup(other.doCleanups)
            other.run_layer(0)
            tracker = other.tracker
            evaluate = head_joint_replay._evaluate

            def wrong_layout(*args, **kwargs):
                if not kwargs["direct"]:
                    return evaluate(*args, **kwargs)
                op = kwargs["adapter"]._TurboPairFormerTriangleAttention
                apply = op.apply
                with patch.object(op, "apply", lambda *a: apply(*a).transpose(1, 2)):
                    return evaluate(*args, **kwargs)

            with (
                patch.object(head_joint_replay, "_evaluate", wrong_layout),
                cpu.assertRaisesRegex(ValueError, "gate source"),
            ):
                tracker._replay(0, tracker.samples[0])
            backward = output_gate_leaf._Leaf.backward

            def wrong_weight(ctx, dy):
                dx, do, dw, *tail = backward(ctx, dy)
                return dx, do, dw + 1, *tail

            with (
                patch.object(output_gate_leaf._Leaf, "backward", wrong_weight),
                cpu.assertRaisesRegex(ValueError, "direct dw linear_g.weight"),
            ):
                tracker._replay(0, tracker.samples[0])
            assert tracker.stats["gate_vjp"] == 0
    finally:
        cpu.doCleanups()


class LeafSmoke(unittest.TestCase):
    settings = head.JointProbeTest.settings
    label = "head"
    check = _KernelProbe.check

    @staticmethod
    def receipts(rank):
        rows = head.JointProbeTest.receipts(rank)
        for row in rows:
            row["proof"].update(version=2, gate_calls=3, gate_dense=3, gate_vjp=3)
        return rows

    @classmethod
    def setUpClass(cls):
        prepare = rerun.prepare

        def stage(root, *args, **kwargs):
            original = prepare(root, *args, **kwargs)
            cls.original = json.loads(json.dumps(original))
            return leaf.adapt(root, original)

        with patch.object(rerun, "prepare", stage):
            _KernelProbe.setUpClass.__func__(cls)

    def test_single_smoke(self):
        cmd = [*head.JointProbeTest.command, "--output-leaf-check", "--candidate-smoke"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(plan["stop"], 205)
        (command,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-t 00:15:00", command)
        for flag in ("--candidate-smoke", "--head-joint", "--head-check"):
            bad = cmd.copy()
            bad.remove(flag)
            with self.subTest(flag=flag):
                self.assertNotEqual(
                    subprocess.run(bad, capture_output=True).returncode, 0
                )

    def test_scope_and_pin_checks(self):
        rerun.validate_head(self.original)
        with self.assertRaises(ValueError):
            rerun.validate_head(self.plan)
        self.assertEqual(self.plan["changes"], self.original["changes"])
        for side in ("baseline", "candidate"):
            tools = self.root / side / "src" / leaf.TOOLS
            for key, (name, digest) in (rerun.HEAD_HELPERS | leaf.PINS).items():
                self.assertEqual(self.plan[f"{key}_sha256"], digest)
                self.assertEqual(rerun.sha(tools / name), digest)
            for name in ("prefix.py", "trace_rank.py", "suite.py", "launch.sh"):
                self.assertEqual(rerun.sha(tools / name), rerun.sha(rerun.HERE / name))
        leaf.graph_depth.sources(self.root, self.plan)
        for filename, digest in rerun.HEAD_JOINT.values():
            self.assertEqual(rerun.sha(rerun.HERE / filename), digest)
        tools = self.root / "candidate/src" / leaf.TOOLS
        with replaced(tools / "output_gate_leaf.py", "w.bfloat16()", "w.float()"):
            self.check(valid=False)
        with replaced(
            self.root / "plan.json", self.plan["head_replay_sha256"], "a" * 64
        ):
            self.check(valid=False)

    def test_postcheck_and_legacy_rejection(self):
        self.check()
        with self.assertRaises(ValueError):
            verify_head_joint.validate(self.receipts(0)[0]["proof"])
        for field in ("gate_calls", "gate_dense", "gate_vjp", "direct_dx", "stock_y"):
            with (
                self.subTest(field=field),
                replaced(self.proof, f'"{field}": 3', f'"{field}": 2'),
            ):
                self.check(valid=False)
        with replaced(self.proof, '"direct_dw": 18', '"direct_dw": 17'):
            self.check(valid=False)
        with replaced(
            self.proof,
            self.proof.read_text(),
            json.dumps(head.JointProbeTest.receipts(7)),
        ):
            self.check(valid=False)

    @unittest.skipUnless(
        all(find_spec(name) for name in ("torch", "triton", "gemmi")),
        "CPU rehearsal needs the project runtime",
    )
    def test_checkpoint_replay(self):
        result = subprocess.run(
            [sys.executable, "-B", "-", rerun.HERE / "test_verify_head_joint.py"],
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
