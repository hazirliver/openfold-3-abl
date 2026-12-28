"""Isolated timing rehearsals with synthetic receiver runs and CPU checkpoints."""

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from scripts.openbind.profiling import stack_softmax_prepare as prep
from scripts.openbind.profiling import test_stack_adds_pair as training
from scripts.openbind.profiling import test_stack_adds_pair_prepare as dry
from scripts.openbind.profiling.test_graph_depth import replaced, write

rerun, pair = prep.rerun, prep.pair
prepare = training.prepare
JOBS = (9700, 9701)


def proof(mode):
    direct = mode == "softmax"
    return dict(
        version=2,
        crop=768,
        mode=mode,
        forward=24,
        recompute=24,
        ordered=0 if direct else 48,
        softmax=48 if direct else 0,
        strided_launches=48 if direct else 0,
        backwards=24 if direct else 0,
    )


def arm(root, ref, key, job, seconds, *, loop=False):
    folder, run = training.arm(root, ref, key, job, seconds, loop=loop)
    mode = prep.ROLES[key.removeprefix("candidate-adds-")]
    for rank in range(8):
        write(
            folder / f"rank-{rank}/adds-counts.json",
            [dict(rank=rank, step=step, proof=proof(mode)) for step in range(201, 401)],
        )
    return folder, run


def smoke(stage):
    """Recreate a private smoke tree from the published 40 numeric proofs."""
    root = stage / prep.SMOKE
    plan = prepare(root, adds_check=True, adds_control=True)
    prep.smoke.adapt(root, plan)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("candidate candidate-smoke 9608\n")
    base = root / "candidate"
    run = base / "runs/compare-turbo-768-9608"
    run.mkdir()
    folder = base / "turbo-768-markers.job9608"
    folder.mkdir()
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(folder))
    (folder / "id").write_text("9608")
    (folder / "run").write_text(str(run))
    (folder / "partial-verified").touch()
    (folder / "config").write_text("turbo 768 markers 202 204 205 0")
    write(folder / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    archive = pair.read(
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/bias-softmax-768-upstream.json"
    )
    for rank in range(8):
        out = folder / f"rank-{rank}"
        out.mkdir()
        write(
            out / "adds-checks.json",
            [
                dict(step=p["step"], rank=rank, proof=p)
                for p in archive["proofs"][rank * 5 : rank * 5 + 5]
            ],
        )
    return folder


def exercise():
    """Test the actual staged timed routing, with CPU versions of CUDA calls."""
    import runpy
    import sys
    from functools import wraps
    from unittest.mock import patch

    import torch
    from torch.utils.checkpoint import checkpoint

    from scripts.openbind.profiling import adds_fast, bias_softmax, verify_bias_adds

    test = runpy.run_path(sys.argv[1])["CaptureTests"]()
    test.setUp()
    visits = []

    def backward():
        outputs = [
            checkpoint(test.attention, *test.inputs, use_reentrant=False)
            for _ in range(24)
        ]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            grads = torch.autograd.grad(outputs, test.inputs, (test.dy,) * 24)
        return (*outputs, *grads)

    def launch(which, x, y, z=None):
        visits.append(which)
        if which == 0:
            assert not z.is_contiguous() and not torch.is_autocast_enabled("cpu")
            return torch.softmax((x + y) + z, dim=-1)
        assert which == 2 and torch.is_autocast_enabled("cpu")
        return torch.ops.aten._softmax_backward_data.default(y, x, -1, x.dtype)

    def forward(x, mask, bias):
        return bias_softmax._launch(0, x, mask, bias)

    def vjp(p, dy):
        return bias_softmax._launch(2, p, dy.contiguous())

    try:
        expected = backward()
        state = torch.get_rng_state()
        device = torch.device("cpu")
        with (
            patch.object(bias_softmax, "_forward", forward),
            patch.object(bias_softmax, "_backward", vjp),
            patch.object(bias_softmax, "_launch", launch),
            patch.object(torch.cuda, "synchronize", side_effect=AssertionError),
            patch.object(torch.Tensor, "register_hook", side_effect=AssertionError),
        ):
            assert adds_fast.MODES == ("ordered", "softmax")
            for mode in adds_fast.MODES:
                visits.clear()
                tracker = adds_fast._Timing(test.module, device, mode)
                try:
                    with torch.no_grad():
                        test.attention(*test.inputs)
                    assert not visits
                    inner = test.module._attention

                    @wraps(inner)
                    def first(*a, inner=inner, **kw):
                        return inner(*a, **kw)

                    with patch.object(test.module, "_attention", first):
                        actual = backward()
                        row = tracker.receipt()
                    assert row == proof(mode)
                    assert visits.count(0) == row["strided_launches"]
                    assert visits.count(2) == row["backwards"]
                    tracker.close()
                    for a, b in zip(expected, actual, strict=True):
                        verify_bias_adds._equal(a.detach(), b, "timing parity")
                    assert torch.equal(torch.get_rng_state(), state)
                finally:
                    tracker.remove()
                assert bias_softmax._launch is launch
                assert test.module._attention is test.original

            tracker = adds_fast._Timing(test.module, device, "softmax")
            try:
                with test.assertRaises(ValueError):
                    bias_softmax._launch(1)
                backward()
                tracker.counts["backwards"] -= 1
                with test.assertRaises(ValueError):
                    tracker.receipt()
            finally:
                tracker.remove()
            assert bias_softmax._launch is launch
            assert test.module._attention is test.original
    finally:
        test.doCleanups()


class Rehearsal(unittest.TestCase):
    def setup(self, loop):
        self.stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.stage / "profiling/private"
        self.plan = prepare(self.root, receiver_pair=True, receiver_loop=loop)
        self.plan.update(nodes=1, per_node=8, train_seed=42)

    def check(self, loop):
        self.setup(loop)
        folders = []

        def fixture(root, ref, key, job, seconds):
            folder, run = arm(root, ref, key, job + 100, seconds, loop=loop)
            folders.append(folder)
            return folder, run

        dry.PrepareTest._dry_and_postcheck(self, pair, prep.adapt, fixture)
        prep.validate_plan(self.plan)
        self.assertIn(rerun.PHASE_CORE, rerun.graph_probe_check(self.plan))
        with self.assertRaises(ValueError):
            pair.validate_plan(self.plan)
        for side in ("baseline", "candidate"):
            tools = self.root / side / "src" / prep.smoke.TOOLS
            for name, digest in prep.pins(loop).items():
                self.assertEqual(rerun.sha(tools / name), digest)
        for change in (
            dict(stack_softmax_pair=1),
            dict(original_mode="softmax"),
            dict(fused_mode="ordered"),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(adds_smoke_job=9513),
            dict(softmax_kernel_sha256="a" * 64),
            dict(receiver_loop=not loop),
            dict(receiver_sha256="0" * 64),
        ):
            with self.assertRaises(ValueError):
                prep.validate_plan(self.plan | change)
        return folders

    def test_stock(self):
        self.check(False)

    def test_cli(self):
        command = [
            sys.executable,
            "-BS",
            rerun.__file__,
            "--stack-adds-pair",
            "--stack-softmax",
            "--pairs",
            "1",
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            "worker-1",
        ]
        for loop in (False, True):
            cmd = command + (["--receiver-loop"] if loop else [])
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Local rehearsal only.", result.stdout)
            plan, _ = json.JSONDecoder().raw_decode(result.stdout)
            prep.validate_plan(plan)
            self.assertEqual(plan.get("receiver_loop", False), loop)
            self.assertEqual(plan["adds_rank_sha256"], prep.pins(loop)[pair.ENTRY])
        command.remove("--stack-adds-pair")
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)

    def test_loop_and_reader(self):
        folders = self.check(True)
        fixture = smoke(self.stage)
        (self.root / "submission/ids").write_text(
            "".join(
                f"candidate {k} {j}\n" for k, j in zip(pair.KEYS, JOBS, strict=True)
            )
        )

        def read():
            return subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    "-m",
                    "scripts.openbind.profiling.stack_adds_pair",
                    *map(str, JOBS),
                ],
                cwd=self.root,
                env=dict(os.environ, PYTHONPATH="candidate/src"),
                text=True,
                capture_output=True,
            )

        result = read()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(row["smoke_job"], 9608)
        self.assertEqual(row["comparison"]["compiled_calls_per_run"], 51200)
        for key, role in prep.ROLES.items():
            self.assertEqual(row[f"{key}_mode"], role)
            self.assertEqual(row[key]["first_clip_calls"], 1)
            self.assertEqual(row[key]["coverage"][role], 76800)
            self.assertEqual(
                row[key]["coverage"]["backwards"], 38400 if key == "fused" else 0
            )
        for file, old, new in (
            (
                folders[1] / "rank-7/adds-counts.json",
                '"backwards": 24',
                '"backwards": 23',
            ),
            (folders[0] / "rank-0/adds-counts.json", '"ordered": 48', '"ordered": 47'),
            (
                fixture / "rank-0/adds-checks.json",
                '"probabilities": 2',
                '"probabilities": 1',
            ),
        ):
            with replaced(file, old, new):
                self.assertNotEqual(read().returncode, 0)

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
    def test_cpu(self):
        self.setup(False)
        prep.adapt(self.root, self.plan)
        script = (
            "import sys\n"
            + inspect.getsource(proof)
            + "\n"
            + inspect.getsource(exercise)
        )
        result = subprocess.run(
            [sys.executable, "-B", "-", rerun.HERE / "test_verify_bias_adds.py"],
            input=script + "\nexercise()\n",
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src", CUDA_VISIBLE_DEVICES=""),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
