"""Offline phase rehearsal, trainer callback replay and local Slurm stubs."""

import ast
import gc
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import gc768_launch as run
from scripts.openbind.profiling import rerun, test_phase_probe, trainer_gc
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_seed_smoke import JOB, stub_transport

NODE = "worker-7"


def scheduler(tmp, stage):
    """Add the preflight files to the same synthetic 9310 reference."""
    env = stub_transport(tmp, stage)
    name = "parent-cueq-384-8051"
    with (stage / "pilot.env").open("a") as stream:
        stream.write(f"PARENT={name}\nAUDIT_768=audit-8050\n")
    parent = stage / "runs" / name
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    write(
        parent / "summary.json",
        dict(
            complete=True,
            finite=True,
            world_size=8,
            start_step=0,
            end_step=200,
            updates=200,
        ),
    )
    (parent / "runner.yaml").write_text("data_seed: 42\n")
    (stage / "env/installed-8399.txt").write_text("turbopairformer==0.1.3.post1\n")
    for file in [
        stage / "env/runtime-8399.tar",
        stage / "pilot.verified",
        stage / "pilot.sha256",
        stage / "pilot/train_pdb_subset.yaml",
        parent / "checkpoints/last.ckpt",
        *(parent / f"replay/epoch-00001/rank-{rank:05d}.pt" for rank in range(8)),
    ]:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture")
    return env


class GCLaunchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.tmp = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        tools = cls.tools = run.stage(tmp / "trial")

        class Fixture(test_phase_probe.AuxiliaryProbeTest):
            command = run.command(tools, NODE)

        cls.addClassCleanup(Fixture.doClassCleanups)
        with (
            patch.object(rerun, "HERE", tools),
            patch.object(rerun, "ROOT", tools.parents[2]),
        ):
            Fixture.setUpClass()
        cls.case = Fixture
        cls.env = scheduler(tmp, Fixture.stage)

    def test_private_rehearsal(self):
        dry = run.rehearsal(self.tools, NODE)
        plan, _ = json.JSONDecoder().raw_decode(dry)
        self.assertIn("Local rehearsal only", dry)
        self.assertEqual(plan["manifests"]["candidate/helpers"], run.HELPERS)
        self.assertEqual((plan["nodes"], plan["per_node"], plan["stop"]), (1, 8, 244))
        self.assertTrue(plan["phase_probe_reference"].endswith("-9310"))
        self.assertEqual(rerun.sha(self.tools / "phase_clock.py"), run.phase.CLOCK)
        self.assertEqual(rerun.sha(rerun.HERE / "trace_rank.py"), run.phase.TRACE)
        original = (rerun.HERE / "trace_rank.py").read_text()
        staged = (self.tools / "trace_rank.py").read_text()
        self.assertNotIn('"index_call"', staged)
        self.assertEqual(
            staged.count("torch.cuda.synchronize("),
            original.count("torch.cuda.synchronize("),
        )
        for value in ("auto", "worker-1,worker-2", "worker-11"):
            with self.assertRaises(ValueError):
                run.command(self.tools, value)
        with (
            replaced(self.tools / "trace_rank.py", "last=244", "last=245"),
            self.assertRaises(ValueError),
        ):
            run.rehearsal(self.tools, NODE)

    def test_gc_boundary_callback(self):
        # Execute the private GC clauses in isolation from Lightning and CUDA.
        tree = ast.parse((self.tools / "trace_rank.py").read_text())

        def callback(name):
            (method,) = (
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == name
            )
            (clause,) = (
                part
                for part in method.body
                if isinstance(part, ast.If)
                and ast.unparse(part.test) in ("phases", "hasattr(self, 'gc_probe')")
                and "gc_probe" in ast.unparse(part)
            )
            return compile(ast.Module([clause], []), "trace_rank.py", "exec")

        start, boundary, abort = map(
            callback, ("on_train_start", "on_train_batch_end", "on_exception")
        )
        out = self.tmp / "rank-7"
        out.mkdir()
        state = SimpleNamespace()
        env = dict(
            self=state,
            phases=True,
            trainer=SimpleNamespace(global_rank=7),
            rank=7,
            aux_queue=True,
            receiver=object(),
            json=json,
            out=out,
            events=[],
        )
        policy = gc.isenabled(), gc.get_threshold(), gc.callbacks.copy()
        exec(start, env)
        self.addCleanup(state.gc_probe.remove)
        stamps = []
        for step in range(201, 245):
            self.assertFalse((out / "gc.json").exists())
            stamps.append(monotonic_ns())
            env["events"].append(dict(time=stamps[-1]))
            env["step"] = step
            exec(boundary, env)
        receipt = json.loads((out / "gc.json").read_text())
        trainer_gc.validate(receipt, 7, last=244)
        self.assertEqual(receipt["boundaries"], stamps)
        self.assertEqual((gc.isenabled(), gc.get_threshold(), gc.callbacks), policy)
        exec(start, env)
        self.addCleanup(state.gc_probe.remove)
        exec(abort, env)
        self.assertEqual((gc.isenabled(), gc.get_threshold(), gc.callbacks), policy)

    def simulated(self, mode, **extra):
        calls = self.tmp / self.id()
        result = subprocess.run(
            [*run.command(self.tools, NODE), mode],
            cwd=self.tools.parents[2],
            env=dict(self.env, CALLS=str(calls), **extra),
            text=True,
            capture_output=True,
        )
        if mode == "--check" or result.returncode:
            self.assertFalse(calls.exists())
        return result

    def test_synthetic_submission(self):
        check = self.simulated("--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        result = self.simulated("--submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        (line,) = (self.tmp / self.id()).read_text().splitlines()
        self.assertIn(
            "-N1 -n8 --ntasks-per-node=8 --gres=gpu:nvidia_h100_80gb_hbm3:8"
            " -t 00:25:00 -w worker-7 ",
            line,
        )
        self.assertIn(f"candidate candidate-phases {JOB}", result.stdout)

    def test_unavailable_or_unverified(self):
        for flag in ("BUSY", "PENDING"):
            result = self.simulated("--submit", **{flag: NODE})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Placement unavailable", result.stderr)
        with replaced(self.case.ref / "runtime-8399.sha256", "d" * 64, "a" * 64):
            result = self.simulated("--submit")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Wrong runtime for job 9310", result.stderr)


if __name__ == "__main__":
    unittest.main()
