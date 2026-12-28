"""Offline checks of residual profiler acquisition and forward-only capture."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from contextlib import chdir, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import residual_counters as counters

HERE = Path(__file__).resolve().parent


def example():
    """Synthetic H100 preflight for offline counter extraction tests."""
    dense = [75497472, 98304, 128, 1]
    cases = []
    for layout in ("dense", "transposed"):
        stride = dense if layout == "dense" else [75497472, 128, 98304, 1]
        for arm in ("native", "fused"):
            cases.append(
                dict(
                    arm=f"{layout}-{arm}",
                    residual_stride=stride,
                    update_stride=dense,
                    output_stride=stride,
                    upstream_stride=stride,
                    exact=1,
                    gradients_exact=1,
                    finite=1,
                    rng_unchanged=1,
                    inputs_unchanged=1,
                )
            )
    return dict(
        tokens=768,
        device="NVIDIA H100 80GB HBM3",
        torch="2.10.0+cu128",
        seed=42,
        dropout=0.25,
        shape=[1, 768, 768, 128],
        mask_shape=[1, 1, 768, 128],
        mask_nonzero=73728,
        warmup=4,
        cases=cases,
    )


class TestProtocol(unittest.TestCase):
    def test_check_log(self):
        row = json.loads(json.dumps(example()))
        self.assertIs(counters.validate(row), row)
        for mutate in (
            lambda d: d.update(private="unexpected"),
            lambda d: d.update(mask_nonzero=True),
            lambda d: d.update(mask_nonzero=768 * 128),
            lambda d: d.update(warmup=3),
            lambda d: d["cases"].pop(),
            lambda d: d["cases"].reverse(),
            lambda d: d["cases"][0].update(rng_unchanged=0),
            lambda d: d["cases"][1].update(exact=True),
            lambda d: d["cases"][2].update(
                update_stride=d["cases"][2]["output_stride"]
            ),
            lambda d: d["cases"][3].update(
                upstream_stride=d["cases"][3]["update_stride"]
            ),
            lambda d: d["cases"][3].update(gradients_exact=0),
        ):
            row = example()
            mutate(row)
            with self.assertRaises(ValueError):
                counters.validate(row)

    def test_invocation_limits(self):
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            for tool, count in (("nsys", 1), ("ncu", 8)):
                for _ in range(count):
                    path = counters.begin("dense-native", tool)
                    with path.open("a") as log:
                        log.write("ok\n")
                with self.assertRaises(RuntimeError):
                    counters.begin("dense-native", tool)
                counters.begin("transposed-fused", tool)
                with self.assertRaises(RuntimeError):
                    counters.begin("transposed-fused", tool)
            with self.assertRaises(ValueError):
                counters.begin("other", "ncu")

    def test_driver(self):
        # Record every timeout command instead of executing any GPU tools.
        script = HERE / "residual_counters.sh"
        subprocess.run(["bash", "-n", script], check=True)
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(
                [
                    "bash",
                    "-c",
                    'timeout() { echo "$*" >> commands; }; source "$0"',
                    script,
                ],
                cwd=temp,
                check=True,
            )
            lines = (Path(temp) / "commands").read_text().splitlines()
            metrics = (Path(temp) / "requested.txt").read_text().strip()
        self.assertEqual(len(lines), 14)
        budget = sum(int(t[:-1]) for line in lines for t in line.split()[1:3])
        self.assertLessEqual(budget, 1515)
        replay = "python -B -m scripts.openbind.profiling.residual_counters"
        self.assertTrue(lines[1].endswith(replay))
        for i, arm in enumerate(counters.ARMS):
            system, compute, export = lines[2 + 3 * i : 5 + 3 * i]
            self.assertIn("-c cudaProfilerApi --capture-range-end=stop", system)
            self.assertIn("--export=sqlite", system)
            self.assertIn("--profile-from-start off --replay-mode application", compute)
            self.assertIn("--cache-control none --clock-control none", compute)
            self.assertIn("--metrics " + metrics, compute)
            for command, tool in ((system, "nsys"), (compute, "ncu")):
                self.assertTrue(
                    command.endswith(f"-o {arm} {replay} --profile {arm} --tool {tool}")
                )
            self.assertIn(
                f"-i {arm}.ncu-rep --page raw --print-units base --csv", export
            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class TestForward(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.data = counters.inputs(16, "cpu")

    def test_fixed_draw_and_views(self):
        import torch

        x, update, upstream, mask = self.data
        self.assertTrue(0 < torch.count_nonzero(mask).item() < mask.numel())
        before = torch.get_rng_state()
        for stem in counters.ARMS:
            result = counters.check(stem, self.data)
            swapped = stem.startswith("transposed")
            for key, value in (("residual_stride", x), ("upstream_stride", upstream)):
                actual = value.transpose(1, 2) if swapped else value
                self.assertEqual(result[key], list(actual.stride()))
            self.assertEqual(result["update_stride"], list(update.stride()))
            self.assertEqual(result["output_stride"], result["residual_stride"])
            self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_profiler_boundary(self):
        import torch

        events = []
        driver = SimpleNamespace(
            cudaProfilerStart=lambda: events.append("start"),
            cudaProfilerStop=lambda: events.append("stop"),
        )

        @contextmanager
        def nvtx(label):
            events.append(label)
            yield
            events.append("end")

        native, grad = counters.native, torch.autograd.grad

        def forward(x, update, mask):
            events.append("call")
            self.assertIs(update, self.data[1])
            self.assertIs(mask, self.data[3])
            return native(x, update, mask)

        def backward(y, args, dy):
            events.append("backward")
            return grad(y, args, dy)

        with (
            patch.object(torch.cuda, "cudart", return_value=driver),
            patch.object(torch.cuda, "check_error"),
            patch.object(torch.cuda, "synchronize", lambda: events.append("sync")),
            patch.object(torch.cuda.nvtx, "range", nvtx),
            patch.object(counters, "native", forward),
            patch.object(torch.autograd, "grad", backward),
        ):
            counters.check("transposed-native", self.data, profile=True)
        self.assertEqual(
            events,
            ["call"] * 4
            + ["sync", "start", "forward", "call", "end", "sync", "stop", "backward"],
        )

    def test_reject_rng_or_arithmetic_change(self):
        import torch

        def redraw(x, update, mask):
            torch.rand(())
            return x + update * mask

        def single_round(x, update, mask):
            return (x.float() + update.float() * mask.float()).bfloat16()

        for wrong in (redraw, single_round):
            with patch.object(counters, "native", wrong), self.assertRaises(ValueError):
                counters.check("dense-native", self.data)


if __name__ == "__main__":
    unittest.main()
