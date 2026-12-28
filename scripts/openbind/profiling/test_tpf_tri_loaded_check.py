"""Run the emitted verifier with CPU-only stand-ins for the installed ABI."""

import inspect
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import tpf_tri_build as builder
from scripts.openbind.profiling.tpf_tri_loaded_check import check_loaded


class Tensor:
    shape = (1, 768, 768, 128)
    dtype = "bf16"
    device = "cuda"
    _version = 0

    def __init__(self, value):
        self.value = value

    def clone(self):
        return Tensor(self.value)

    def data_ptr(self):
        return id(self)

    def stride(self):
        return (1,)

    def contiguous(self):
        return self

    def view(self, dtype):
        if dtype != "uint8":
            raise AssertionError("Expected byte comparison")
        return self.value


class Loaded(unittest.TestCase):
    def setUp(self):
        # Exercise the actual source transfer with no module globals available.
        namespace = {}
        exec(inspect.getsource(check_loaded), namespace)
        self.run_check = namespace["check_loaded"]
        self.inputs = tuple(map(Tensor, range(12)))
        self.dy = Tensor(12)
        self.forward_calls = []
        self.backward_calls = []
        self.owners = {}
        self.error = None
        self.cpu = self.gpu = 0
        self.torch = SimpleNamespace(
            Tensor=Tensor,
            uint8="uint8",
            isfinite=lambda t: SimpleNamespace(
                all=lambda: SimpleNamespace(item=lambda: math.isfinite(t.value))
            ),
            equal=lambda a, b: a == b,
            get_rng_state=lambda: self.cpu,
            cuda=SimpleNamespace(
                device_count=lambda: 1,
                get_rng_state=lambda: self.gpu,
                synchronize=Mock(),
            ),
        )

        def projections():
            def trimul_in_fwd():
                return 11

            def trimul_out_fwd(value):
                return Tensor(value + 1)

            return SimpleNamespace(
                trimul_in_fwd=trimul_in_fwd, trimul_out_fwd=trimul_out_fwd
            )

        self.stock = projections()
        self.stock.__file__ = "wheel"
        self.modules = (
            SimpleNamespace(trimul_in_fwd=projections().trimul_in_fwd),
            SimpleNamespace(trimul_out_fwd=projections().trimul_out_fwd),
        )
        self.op = SimpleNamespace(
            __file__="python",
            _get_ext=lambda: self.stock,
            _trimul_forward_impl=self.forward,
            _trimul_backward_impl=self.backward,
        )
        self.enterContext(
            patch.dict(sys.modules, turbopairformer=SimpleNamespace(_trimul=self.op))
        )
        self.enterContext(patch("inspect.isbuiltin", side_effect=callable))
        self.enterContext(
            patch.object(builder.out, "inputs", return_value=(self.inputs, self.dy))
        )
        self.hashes = {"python": builder.out.PYTHON, "wheel": builder.out.WHEEL}
        self.enterContext(
            patch.object(builder.sr, "digest", side_effect=self.hashes.get)
        )

    def forward(self, module, *args):
        self.assertEqual(args[:-2], self.inputs)
        direction, save = args[-2:]
        trial = module is not self.stock
        self.forward_calls.append((trial, direction, save))
        if trial and self.error == "bypass":
            module = self.stock
        x = module.trimul_in_fwd()
        output = module.trimul_out_fwd(x)
        saved = [Tensor(i) for i in range(21)]
        if trial and direction and not save:
            if self.error == "extra":
                module.trimul_in_fwd()
            if self.error == "output":
                output.value += 1
            if self.error == "state":
                saved[-1].value += 1
            if self.error == "state length":
                saved.pop()
            if self.error == "metadata":
                direction = False
            if self.error == "device":
                saved[3].device = "other"
            if self.error == "input":
                self.inputs[0].value += 1
            if self.error == "version":
                self.dy._version += 1
            if self.error == "cpu":
                self.cpu += 1
            if self.error == "gpu":
                self.gpu += 1
        if save:
            self.owners[id(saved)] = trial
        return output, saved, direction, output.shape, output.dtype

    def backward(self, module, dy, state, direction, shape, dtype):
        self.assertIs(module, self.stock)
        self.assertIs(dy, self.dy)
        self.assertEqual((len(state), shape, dtype), (21, Tensor.shape, Tensor.dtype))
        trial = self.owners.pop(id(state))
        self.backward_calls.append((trial, direction))
        grads = [Tensor(0), None, *map(Tensor, range(1, 11)), None]
        if trial and direction:
            if self.error == "gradient":
                grads[-2].value += 1
            if self.error == "nonfinite":
                grads[0].value = math.inf
            if self.error == "mask":
                grads[1] = Tensor(0)
            if self.error == "missing":
                grads[3] = None
            if self.error == "length":
                grads.pop()
        return grads

    def verify(self):
        return self.run_check(self.torch, builder, self.modules)

    def test_dispatch_and_counts(self):
        row = self.verify()
        self.assertEqual(
            row,
            dict(
                orientations=2,
                forward=4,
                inference=2,
                backward=2,
                input_calls=4,
                output_calls=4,
                output_tensors=4,
                saved_tensors=84,
                gradients=22,
                input_tensors=13,
                rng_checks=2,
            ),
        )
        self.assertTrue(all(type(v) is int for v in row.values()))
        self.assertEqual(
            self.forward_calls,
            [
                (trial, outgoing, save)
                for outgoing in (False, True)
                for save in (True, False)
                for trial in (False, True)
            ],
        )
        self.assertEqual(
            self.backward_calls,
            [(False, False), (True, False), (False, True), (True, True)],
        )
        self.torch.cuda.synchronize.assert_called_once_with()

    def test_changed_results_or_state(self):
        for fault in (
            "bypass",
            "extra",
            "output",
            "state",
            "state length",
            "metadata",
            "device",
            "input",
            "version",
            "cpu",
            "gpu",
            "gradient",
            "nonfinite",
            "mask",
            "missing",
            "length",
        ):
            self.error = fault
            self.backward_calls.clear()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.verify()

    def test_module_binding(self):
        a, b = self.modules
        for wrong in ((a,), (a, a), (b, a), (self.stock, b), (a, self.stock)):
            with self.subTest(modules=wrong), self.assertRaises(ValueError):
                self.run_check(self.torch, builder, wrong)
        with (
            patch.object(a, "trimul_in_fwd", self.stock.trimul_in_fwd),
            self.assertRaises(ValueError),
        ):
            self.verify()
        for module in self.hashes:
            with (
                patch.dict(self.hashes, {module: "bad"}),
                self.assertRaises(ValueError),
            ):
                self.verify()
        self.assertFalse(self.forward_calls)
