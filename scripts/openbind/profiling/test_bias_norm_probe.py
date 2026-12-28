"""Offline receipt, private launch, and synthetic CPU autograd checks."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import bias_norm_prepare as build
from scripts.openbind.profiling import bias_norm_probe as probe


def example(delta=1.0):
    path = (
        build.rerun.ROOT
        / "docs/research/profiling/hopper-20261225"
        / "pair-grad-768-ordered.json"
    )
    old = json.loads(path.read_text())
    assert (old["job_id"], old["capture_job"], old["input_sha256"]) == (
        9265,
        probe.CAPTURE,
        probe.DIGEST,
    )
    row = old["records"][0]
    counts = dict(output=768 * 768 * 128, input=768 * 768 * 128, weight=128, bias=128)
    row.update(
        gpu=probe.checks.GPU,
        torch=probe.checks.TORCH,
        no_alias=1,
        elements=counts,
        mismatched_elements=dict.fromkeys(counts, 0),
        bitwise=dict.fromkeys(counts, 1),
        relative_l2=dict.fromkeys(counts, 0.0),
        max_abs=dict.fromkeys(counts, 0.0),
        repeat_exact=dict.fromkeys(probe.ARMS, 1),
        samples=[
            dict(
                first=i % 2,
                stock=dict(
                    no_grad_ms=1.0 + delta,
                    forward_ms=1.0,
                    backward_ms=1.0,
                    total_ms=2.0,
                ),
                grad=dict(
                    no_grad_ms=1.0, forward_ms=1.0, backward_ms=1.0, total_ms=2.0
                ),
            )
            for i in range(20)
        ],
    )
    row.update(probe.summary(row["samples"], row["relative_l2"]))
    return dict(
        old,
        job_id=9888,
        experiment=build.NAME,
        manifest_sha256=build.MANIFEST,
        records=[row],
    )


class Screen(unittest.TestCase):
    def test_projection(self):
        data = example()
        row = build.validate(data, 9888)["records"][0]
        self.assertTrue(row["screen_passed"])
        self.assertEqual(row["projected_saved_ms_per_update"], 48 * (1 + 254 / 180))
        for diff, passed in ((2.08, False), (2.09, True)):
            row = example(0.0)["records"][0]
            for pair in row["samples"]:
                pair["stock"].update(total_ms=2 + diff, backward_ms=1 + diff)
            row.update(probe.summary(row["samples"], row["relative_l2"]))
            self.assertEqual(probe.validate(row)["screen_passed"], passed)
            self.assertAlmostEqual(row["projected_saved_ms_per_update"], 48 * diff)
        # Component medians would imply zero savings. Keep each pair together.
        row = example(0.0)["records"][0]
        for i, pair in enumerate(row["samples"]):
            if i < 8:
                pair["stock"]["no_grad_ms"] += 1
            elif i < 16:
                pair["stock"].update(total_ms=5.0, backward_ms=4.0)
        row.update(probe.summary(row["samples"], row["relative_l2"]))
        self.assertEqual(probe.validate(row)["projected_wins"], 16)
        self.assertTrue(row["screen_passed"])

    def test_numerical_and_timing_rejections_are_readable(self):
        self.assertFalse(
            build.validate(example(-0.5), 9888)["records"][0]["cost_passed"]
        )
        for key, limit in probe.LIMITS.items():
            for scale, passed in ((1, True), (1.001, False)):
                data = example()
                row = data["records"][0]
                row["bitwise"][key] = 0
                row["mismatched_elements"][key] = 42
                row["relative_l2"][key] = scale * limit
                row["max_abs"][key] = 0.01
                row.update(probe.summary(row["samples"], row["relative_l2"]))
                actual = build.validate(data, 9888)["records"][0]
                self.assertEqual(actual["screen_passed"], passed)
                self.assertTrue(actual["cost_passed"])
                self.assertEqual(len(actual["samples"]), 20)

    def test_receipt_tampering(self):
        for path, value in (
            (("rng_unchanged",), True),
            (("no_alias",), 0),
            (("stride", 2), 64),
            (("grad_stride", 1), 128),
            (("step",), 235),
            (("grad_norm",), 1.0),
            (("grad_roundtrip",), 0),
            (("elements", "output"), 128),
            (("mismatched_elements", "bias"), 129),
            (("max_abs", "input"), 0.1),
            (("relative_l2", "weight"), float("nan")),
            (("bitwise", "weight"), 0),
            (("samples", 1, "first"), 0),
            (("samples", 2, "stock", "total_ms"), 0.25),
            (("samples", 3, "grad", "no_grad_ms"), 0),
            (("samples",), []),
            (("medians", "grad", "backward_ms"), 13),
            (("projected_saved_ms_per_update",), 999),
            (("screen_passed",), False),
            (("forward_only_per_update",), 48),
            (("other",), "bogus"),
        ):
            row = target = example()["records"][0]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.validate(row)
        for k, v in dict(
            job_id=9889,
            capture_job=8180,
            input_sha256="a" * 64,
            manifest_sha256="b" * 64,
            experiment="pair-grad",
            crop=640,
        ).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                build.validate(example() | {k: v}, 9888)


class Staging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = build.stage(tmp / "snapshot")

    def test_private_dry_run(self):
        output = io.StringIO()
        with redirect_stdout(output):
            build.run(self.folder, "worker-3", "dry")
        self.assertIn(f"{build.MANIFEST}  hopper.sha256", output.getvalue())
        script = (self.folder / "hopper_probe.sh").read_text()
        self.assertIn("squeue -a -h -t PENDING", script)
        self.assertIn("sinfo -p main -N -h -t idle", script)
        batch = (self.folder / "hopper.sbatch").read_text()
        self.assertIn("#SBATCH --time=00:10:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
        self.assertIn(probe.DIGEST, batch)
        self.assertIn("profiling.bias_norm_probe", batch)
        for worker in ("worker-11", "worker-0,worker-1", "worker-02"):
            with self.assertRaises(ValueError):
                build.run(self.folder, worker, "dry")
        wrong = subprocess.run(
            [
                "bash",
                str(self.folder / "hopper_probe.sh"),
                "dry",
                build.NAME,
                "8180",
                "worker-1",
            ],
            capture_output=True,
        )
        self.assertNotEqual(wrong.returncode, 0)

    def test_staged_reader(self):
        root = self.folder.parents[2]
        out = root / "results-9888"
        out.mkdir()
        (root / "id").write_text("9888")
        (root / "selection").write_text("bias-norm 8181 worker-1")
        (root / "job.log").write_text(f"{probe.checks.GPU}, 580.1, 700.00 W\n")
        (out / "verified").touch()
        (out / "input.sha256").write_text(probe.DIGEST)
        data = example(-0.5)
        (out / "check.log").write_text(json.dumps(data["records"][0]))
        names = [
            root / "pyproject.toml",
            root / "openfold3/__init__.py",
            root / "scripts/openbind/turbo.py",
            *(
                self.folder / f
                for f in (*build.SOURCES.split(), "hopper.sbatch", "hopper_checks.py")
            ),
        ]
        manifest = root / "hopper.sha256"
        manifest.write_text(
            "".join(
                f"{build.rerun.sha(path)}  {path.relative_to(root)}\n" for path in names
            )
        )

        def read():
            return subprocess.run(
                [sys.executable, "-BS", "-", out.name],
                cwd=root,
                input=(self.folder / "hopper_checks.py").read_text(),
                text=True,
                capture_output=True,
            )

        result = read()
        self.assertEqual(result.returncode, 0, result.stderr)
        data["manifest_sha256"] = build.rerun.sha(manifest)
        self.assertEqual(json.loads(result.stdout), data)
        (out / "input.sha256").write_text("a" * 64)
        self.assertNotEqual(read().returncode, 0)


@unittest.skipUnless(find_spec("torch"), "Needs torch")
class CPU(unittest.TestCase):
    def setUp(self):
        import torch

        from scripts.openbind.profiling import check_pair_norm as replay
        from scripts.openbind.profiling.test_pair_norm import Event

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(43)
        self.enterContext(patch.object(torch.cuda, "Event", Event))
        self.enterContext(patch.object(probe, "N", 5))
        x = torch.randn(1, 5, 5, 128).bfloat16().float()
        weight, bias = (torch.randn(128, requires_grad=True) for _ in range(2))
        grad = (torch.randn_like(x) * 1e-5).bfloat16().float()
        norm = grad.norm().item()
        self.enterContext(patch.object(probe, "GRAD_NORM", norm))
        self.enterContext(patch.dict(replay.GRAD_NORMS, {5: norm}))
        args = (x, (128,), weight, bias, 1e-5)
        self.case = replay.unpack(
            dict(
                args=args,
                kwargs={},
                grad=grad,
                label="layer_norm",
                step=236,
                amp=False,
                output=torch.nn.functional.layer_norm(*args).detach(),
            )
        )

    def test_real_autograd_and_upstream(self):
        import torch

        calls = []
        original = torch.autograd.grad

        def observed(y, inputs, dy):
            self.assertTrue(torch.equal(dy.float(), self.case.grad))
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertEqual(inputs[0].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(inputs[0].float(), self.case.x))
            calls.append(y.grad_fn)
            return original(y, inputs, dy)

        with patch.object(torch.autograd, "grad", observed):
            result = probe.measure(self.case, probe.stock)
        self.assertEqual(len(set(calls)), 2 * (probe.WARMUP + probe.PAIRS))
        row = probe.validate(
            dict(result, torch=probe.checks.TORCH, gpu=probe.checks.GPU)
        )
        self.assertEqual(row["mismatched_elements"], dict.fromkeys(probe.LIMITS, 0))
        self.assertEqual(row["medians"]["grad"]["total_ms"], 2)
        self.assertFalse(row["cost_passed"])
        self.assertTrue(row["within_tolerance"])

    def test_finite_errors_survive(self):
        row = probe.measure(self.case, lambda *args: 2 * probe.stock(*args))
        self.assertFalse(row["within_tolerance"])
        self.assertEqual(len(row["samples"]), 20)
        for key in probe.LIMITS:
            self.assertGreater(row["mismatched_elements"][key], 0)
            self.assertGreater(row["max_abs"][key], 0)
            self.assertAlmostEqual(row["relative_l2"][key], 1.0)

    def test_invalid_runtime(self):
        import torch

        def alias(*args):
            return probe.stock(*args) if torch.is_grad_enabled() else args[0].detach()

        def random(*args):
            torch.rand(1)
            return probe.stock(*args)

        def mutate(*args):
            args[0].detach().add_(0)
            return probe.stock(*args)

        for op in (alias, random, mutate):
            with self.subTest(fn=op.__name__), self.assertRaises(ValueError):
                probe.measure(self.case, op)
        for case in (
            self.case._replace(grad=self.case.grad + 1e-11),
            self.case._replace(x=self.case.x.transpose(1, 2)),
        ):
            with self.assertRaises(ValueError):
                probe.measure(case, probe.stock)


if __name__ == "__main__":
    unittest.main()
