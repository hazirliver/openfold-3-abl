"""Local receipt checks and a tiny CPU checkpoint with fake extension calls."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.openbind.profiling import tpf_replay_cache as probe


def example():
    samples = {
        "stock": [[2.5, 10.5, 13.0, 13.1] for _ in range(24)],
        "cache": [[2.5, 8.7, 11.2, 11.3] for _ in range(24)],
    }
    memory = {
        arm: dict(
            base_bytes=2**30,
            forward_bytes=144 * 2**20 + proof["retained_bytes"],
            peak_bytes=2**31,
            release_bytes=0,
        )
        for arm, proof in probe.PROOF.items()
    }
    return deepcopy(
        dict(
            crop=768,
            step=236,
            tpf="0.1.3.post1",
            torch=probe.checks.TORCH,
            gpu=probe.checks.GPU,
            input_sha256=probe.CAPTURE,
            sha256=probe.PINS,
            exact_bitwise_parity=list(probe.sr.LABELS),
            rng_unchanged=True,
            retained_bytes=probe.KEPT,
            dispatch=probe.PROOF,
            allocations=memory,
            timings=dict(
                warmup_pairs=4,
                orders=probe.ORDERS,
                columns_ms=probe.COLUMNS,
                samples_ms=samples,
                **probe.summary(samples),
            ),
        )
    )


class ReceiptTest(unittest.TestCase):
    def test_gate_and_budget(self):
        data = probe.validate(example())
        self.assertEqual(data["retained_bytes"], 297 * 2**20)
        times = data["timings"]
        self.assertTrue(times["screen_passed"])
        self.assertEqual(times["orders"].count(["cache", "stock"]), 12)
        samples = times["samples_ms"]
        for i in range(5):
            samples["cache"][i] = samples["stock"][i]
        times.update(probe.summary(samples))
        self.assertEqual(times["total_wins"], 19)
        self.assertGreater(times["paired_total_saved_ms"], 1.6)
        self.assertFalse(probe.validate(data)["timings"]["screen_passed"])
        samples["cache"] = [[2.5, 9.5, 12.0, 12.2] for _ in range(24)]
        times.update(probe.summary(samples))
        self.assertFalse(probe.validate(data)["timings"]["screen_passed"])

    def test_invalid_evidence(self):
        for path, replacement in (
            (("input_sha256",), "a" * 64),
            (("sha256", "forward"), "a" * 64),
            (("step",), 244),
            (("exact_bitwise_parity",), ["output"]),
            (("rng_unchanged",), 1),
            (("retained_bytes",), probe.KEPT + 1),
            (("dispatch", "cache", "restores"), 0),
            (("dispatch", "stock", "forwards"), 1),
            (("allocations", "cache", "release_bytes"), 1),
            (("allocations", "cache", "forward_bytes"), 1024),
            (("timings", "orders", 0), ["cache", "stock"]),
            (("timings", "samples_ms", "stock", 0, 2), 8.0),
            (("timings", "samples_ms", "stock", 0, 2), float("nan")),
            (("timings", "samples_ms", "cache"), []),
            (("timings", "total_wins"), 23),
            (("timings", "screen_passed"), False),
            (("unexpected",), "private"),
        ):
            data = target = example()
            for name in path[:-1]:
                target = target[name]
            target[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.validate(data)

    def test_staged_reader(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        folder = root / "results-9001"
        folder.mkdir()
        (root / "id").write_text("9001")
        (root / "selection").write_text("tpf-replay-cache 8138 worker-1")
        (root / "job.log").write_text(f"private\n{probe.checks.GPU}, 580.1, 700.00 W\n")
        (folder / "verified").touch()
        (folder / "input.sha256").write_text(probe.CAPTURE)
        receipt = folder / "check.log"
        receipt.write_text(json.dumps(example()))
        names = probe.checks.SOURCES["tpf-replay-cache"].split()
        self.assertTrue(
            {"tpf_replay_cache.py", "tpf_tune_sr.py", "hopper_checks.py"} <= set(names)
        )
        lines = []
        for name in (
            "pyproject.toml",
            "openfold3/__init__.py",
            "scripts/openbind/turbo.py",
            *("scripts/openbind/profiling/" + n for n in ["hopper.sbatch", *names]),
        ):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".py") and name.rsplit("/", 1)[1] in names:
                path.write_bytes(Path(probe.__file__).with_name(path.name).read_bytes())
            else:
                path.touch()
            lines.append(f"{probe.sr.digest(path)}  {name}\n")
        (root / "hopper.sha256").write_text("".join(lines))

        def read():
            return subprocess.run(
                [sys.executable, "-B", "-S", "-", folder.name],
                cwd=root,
                capture_output=True,
                env=dict(os.environ, PYTHONPATH="."),
                text=True,
                input=Path(probe.__file__).read_text(),
            )

        result = read()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), probe.extract(folder))
        self.assertNotIn("private", result.stdout)
        receipt.write_text('{"step":236,"step":999,"secret":"private"}')
        result = read()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("private", result.stderr)
        receipt.write_text(json.dumps(example()))
        (root / "scripts/openbind/turbo.py").write_text("changed")
        with self.assertRaises(ValueError):
            probe.extract(folder)

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_wheel_pins(self):
        root = Path(find_spec("turbopairformer").origin).parent
        self.assertEqual(
            probe.PINS["adapter"], probe.sr.digest(root / "_triangle_attention.py")
        )
        for key, name in (
            ("delta", "delta"),
            ("forward", "forward"),
            ("backward", "dq_dbias"),
        ):
            (wheel,) = (root / "_ext").glob(f"*_{name}_sm90a*.so")
            self.assertEqual(probe.PINS[key], probe.sr.digest(wheel))


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class CheckpointTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        shape = (1, 4, 4, 4, 32)
        dtype = torch.bfloat16
        self.inputs = (
            *(torch.full(shape, v, dtype=dtype, requires_grad=True) for v in (1, 2, 3)),
            torch.zeros(1, 4, 1, 1, 4),
            torch.ones(1, 1, 4, 4, 4, dtype=dtype, requires_grad=True),
        )
        self.dy = torch.ones(shape, dtype=dtype)

        def launch(q, k, v, mask, bias, output, lse, residual):
            output.copy_(q + k + v)
            lse.fill_(3)
            residual.fill_(2)

        def backward(dy, q, k, v, mask, bias, y, lse, shadow):
            return dy * y, dy * lse.unsqueeze(-1).bfloat16(), dy * shadow, None, bias

        fwd = SimpleNamespace(**{probe.ENTRY: Mock(side_effect=launch)})
        bwd = SimpleNamespace(**{probe.sr.ENTRY: Mock(side_effect=backward)})
        self.modules = fwd, bwd
        self.fwd, self.bwd = getattr(fwd, probe.ENTRY), getattr(bwd, probe.sr.ENTRY)

        class TestOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args):
                y = torch.empty_like(args[0])
                lse = torch.empty(shape[:-1])
                shadow = torch.empty_like(y)
                getattr(fwd, probe.ENTRY)(*args, y, lse, shadow)
                ctx.save_for_backward(*args, y, lse, shadow)
                return y

            @staticmethod
            def backward(ctx, dy):
                return getattr(bwd, probe.sr.ENTRY)(dy, *ctx.saved_tensors)

        self.op = TestOp.apply

    def tearDown(self):
        self.assertIs(getattr(self.modules[0], probe.ENTRY), self.fwd)
        self.assertIs(getattr(self.modules[1], probe.sr.ENTRY), self.bwd)

    def test_nonreentrant_replay(self):
        rng = self.torch.get_rng_state()
        outputs = []
        for arm in probe.ARMS:
            values, proof, _ = probe.trial(
                self.modules, self.op, self.inputs, self.dy, arm, verify=True
            )
            outputs.append(values)
            self.assertEqual(proof["forwards"], probe.PROOF[arm]["forwards"])
            self.assertEqual(proof["restores"], int(arm == "cache"))
            self.assertEqual(proof["retained_bytes"], 8448 if arm == "cache" else 0)
        probe.sr.exact(*outputs)
        self.assertTrue(self.torch.equal(rng, self.torch.get_rng_state()))
        self.assertEqual((self.fwd.call_count, self.bwd.call_count), (3, 2))

    def test_abort_and_modified_buffer(self):
        with (
            self.assertRaisesRegex(RuntimeError, "aborted"),
            probe.hooks(self.modules, self.inputs, True, True) as slot,
        ):
            self.op(*self.inputs)
            self.assertIsNotNone(slot.saved)
            raise RuntimeError("aborted")
        self.assertIsNone(slot.saved)
        self.assertIsNone(slot.frozen)
        with probe.hooks(self.modules, self.inputs, True, False) as slot:
            self.op(*self.inputs)
            slot.saved[0].zero_()
            slot.replay = True
            with self.assertRaises(ValueError):
                self.op(*self.inputs)
        self.assertIsNone(slot.saved)

    def test_reject_bad_replay_or_layout(self):
        with probe.hooks(self.modules, self.inputs, True, True) as slot:
            self.op(*self.inputs)
            with self.assertRaises(ValueError):
                self.op(*self.inputs)
            slot.replay = True
            with self.assertRaises(ValueError):
                self.op(self.inputs[0] + 1, *self.inputs[1:])
        with (
            probe.hooks(self.modules, self.inputs, True, False),
            self.assertRaises(ValueError),
        ):
            self.op(self.inputs[0].transpose(1, 2), *self.inputs[1:])

    def test_no_recompute_or_changed_source(self):
        def no_capture(*args):
            return args[0] + args[1]

        def modified(*args):
            y = self.op(*args)
            with self.torch.no_grad():
                args[3].add_(1)
            return y

        for op in (no_capture, modified):
            with self.assertRaises((ValueError, RuntimeError)):
                probe.trial(self.modules, op, self.inputs, self.dy, "cache")

    def test_signed_zero(self):
        a = self.torch.tensor([1.0, -0.0])
        with self.assertRaises(ValueError):
            probe.identical([a], [a.abs()])
