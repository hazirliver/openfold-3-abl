"""Local five-update rehearsal of the compiled stack with ordered indexing."""

import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import openbind
from scripts.openbind.profiling import rerun, suite, test_bmm_probe, verify_group_index
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_prefix import (
    chunk_rows,
    grad_rows,
    layout,
    metrics,
)


def rows(rank):
    return [
        dict(
            rank=rank,
            step=i,
            exact=1,
            rng_equal=1,
            calls=1,
            indices=1234,
            helpers=4,
            reference_splits=4,
            groups=12,
            fallbacks=1,
            fallback_groups=2,
        )
        for i in range(201, 206)
    ]


class StackIndexTest(unittest.TestCase):
    command = [*test_bmm_probe.BmmProbeTest.command, "--stack-index-check"]

    @classmethod
    def setUpClass(cls):
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            experiment="stack-compile",
            candidate="turbo",
            crop=768,
            shared_prefetch=8,
            turbo_runtime=8399,
            stack_index_check=True,
        )
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-smoke").read_text().strip()
        )
        run = cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        ref = cls.ref = root / "runs/compare-cueq-768-8058"
        audit = root / "audit-8050"
        for path in (run / "metrics", ref / "metrics", audit):
            path.mkdir(parents=True)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={rank} workers=1 depth=8 persistent=False\n"
                for rank in range(8)
            )
        )
        cls.calls = {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "turbo_trimul_fallback": 16,
            "_cueq_triangle_attn": 16,
            rerun.NORM_CALL: 492,
            rerun.GRAD_CALL: 468,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
            rerun.INDEX_CALL: 4,
        }
        write(run / "dispatch.json", cls.calls)
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            metrics(rank, audit, ref, run, True)
            write(
                out / "update-checks.json",
                [dict(r, rank=rank, crop=768) for r in grad_rows()],
            )
            write(out / "index-checks.json", rows(rank))
            write(
                run / f"chunk-{rank:05d}.json",
                [dict(r, rank=rank) for r in chunk_rows(True)],
            )
        write(attempt / "rank-0/pair-layout.json", layout())
        cls.env = dict(
            PYTHONPATH=str(root / "candidate/src"),
            PAIR_ROOT=str(root),
            STAGE=str(root),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            STOP="205",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            PARENT="parent-cueq-384-8051",
            SLURM_JOB_NUM_NODES="1",
            SLURM_NTASKS="8",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="8",
        )

    def check(self, valid=True, **extra):
        p = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                self.attempt / "tools/prefix.py",
                self.run_dir,
                self.root / "audit-8050",
                self.ref,
            ],
            cwd=self.root,
            env=self.env | extra,
            capture_output=True,
            text=True,
        )
        if valid:
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(
                json.loads(p.stdout),
                dict(
                    first=201,
                    last=205,
                    ranks=8,
                    matched=40,
                    index=dict(
                        calls=40,
                        indices=49360,
                        helpers=160,
                        reference_splits=160,
                        fallbacks=40,
                        groups=480,
                        fallback_groups=80,
                    ),
                ),
            )
        else:
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("ValueError", p.stderr)

    def test_dry_scope_and_pins(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            check=True,
            capture_output=True,
            text=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_stack_index(plan)
        self.assertEqual(
            plan["expected_calls"],
            [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.INDEX_CALL],
        )
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.STACK_CONTROL_CORE)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.STACK_INDEX_CORE)
        self.assertEqual(
            set(plan["changes"]),
            {rerun.EXPERIMENTS[k] for k in ("group-index", "stack-compile")},
        )
        self.assertEqual(
            (self.root / "submission/ids").read_text(),
            "candidate candidate-smoke 100\n",
        )
        (command,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
        self.assertIn("-t 00:15:00", command)
        for change in (
            dict(nodes=2),
            dict(crop=384),
            dict(stack_index_check=1),
            dict(stack_loop=True),
            dict(index_verifier_sha256="0" * 64),
            dict(index_patch_sha256="0" * 64),
            dict(patch_sha256=rerun.STACK_PLACEMENT_PATCH),
            dict(expected_calls=plan["expected_calls"][:-1]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_stack_index(plan | change)
        for flags in (
            [],
            ["--candidate-phases"],
            ["--matched-screen"],
            ["--candidate-smoke", "--stack-loop"],
            ["--candidate-smoke", "--bmm-probe"],
            ["--candidate-smoke", "--node", "a,b"],
            ["--candidate-smoke", "--experiment", "group-index"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_separate_proofs_and_original_gates(self):
        self.check()
        self.check(False, SLURM_NTASKS="16")
        attempt = self.attempt
        for path, old, new in (
            (self.root / "candidate.patch", "diff --git", "changed"),
            (
                self.root / "baseline/src" / rerun.EXPERIMENTS["group-index"],
                "def get_final_atom_permutation_index",
                "def replaced",
            ),
            (attempt / "rank-7/index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            (attempt / "rank-6/index-checks.json", '"step": 205', '"step": 204'),
            (attempt / "rank-3/index-checks.json", '"rank": 3', '"rank": 4'),
            (attempt / "rank-5/update-checks.json", '"calls": 156', '"calls": 155'),
            (self.run_dir / "chunk-00007.json", '"graphs": 1', '"graphs": 2'),
            (
                self.run_dir / "dispatch.json",
                '"_cueq_triangle_attn": 16',
                '"_cueq_triangle_attn": 15',
            ),
            (
                self.run_dir / "dispatch.json",
                f'"{rerun.INDEX_CALL}": 4',
                f'"{rerun.INDEX_CALL}": 2',
            ),
            (
                self.run_dir / "metrics/rank-00007.jsonl.partial",
                '"example"',
                '"changed"',
            ),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.check(False)
        extra = attempt / "rank-8"
        extra.mkdir()
        self.addCleanup(extra.rmdir)
        proof = extra / "index-checks.json"
        self.addCleanup(proof.unlink)
        proof.symlink_to(attempt / "rank-0/index-checks.json")
        with self.assertRaises(ValueError):
            suite.stack_index_proofs(self.plan, attempt, self.calls)

    def test_no_fast_path_or_missing_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for r in range(8):
                (root / f"rank-{r}").mkdir()
                write(
                    root / f"rank-{r}/index-checks.json",
                    [dict(row, fallbacks=4, fallback_groups=12) for row in rows(r)],
                )
            with self.assertRaisesRegex(ValueError, "Only stock"):
                suite.stack_index_proofs(self.plan, root, self.calls)
            write(root / "rank-7/index-checks.json", rows(7)[:-1])
            with self.assertRaisesRegex(ValueError, "five-update"):
                suite.stack_index_proofs(self.plan, root, self.calls)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("biotite"),
        "Needs the local CPU tensor environment",
    )
    def test_cpu_indices_from_staged_source(self):
        from openfold3.core import utils
        from scripts.openbind.profiling import check_group_index as tensors

        target = self.root / "candidate/src" / rerun.EXPERIMENTS["group-index"]
        spec = importlib.util.spec_from_file_location("_index_768", target)
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
        trainer = SimpleNamespace(global_rank=7, global_step=200)
        with (
            patch.object(utils, "permutation_alignment", candidate),
            patch.dict(os.environ, PAIR_ROOT=str(self.root)),
        ):
            checks = verify_group_index.install(None, trainer)
            for step in range(201, 206):
                trainer.global_step = step - 1
                order = "sorted" if step % 2 else "unsorted"
                batch, expected = tensors.fixture(768, order, "cpu")
                actual = candidate.get_final_atom_permutation_index(**batch)
                tensors.exact(actual, expected)
            totals = verify_group_index.validate(checks, 7)
            self.assertEqual(totals["indices"], 44160)
            self.assertEqual(totals["helpers"], 10)
            self.assertEqual(totals["fallbacks"], 4)

    def test_trace_keeps_backward_checks(self):
        class Metrics:
            on_train_start = on_train_batch_start = Mock()
            on_train_batch_end = on_exception = _flush_ready = Mock()

        modules = {
            name: Mock()
            for name in (
                "torch",
                "torch.utils.data.dataloader",
                "openfold3.core.model.layers",
                "openfold3.core.model.primitives",
                "openfold3.core.utils",
            )
        }
        modules["torch"].cuda.memory_allocated.return_value = 0
        modules["torch"].cuda.memory_reserved.return_value = 0
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (
            patch.dict(
                os.environ,
                self.env | dict(OUT=str(directory), SLURM_PROCID="7"),
                clear=True,
            ),
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", ["trace_rank.py", "synthetic"]),
            patch.object(
                openbind, "metrics", SimpleNamespace(UpdateMetrics=Metrics), create=True
            ),
            patch.object(openbind, "pilot_rank", Mock(), create=True),
            patch.object(
                verify_group_index, "install", return_value=rows(7)
            ) as install,
        ):
            trace = runpy.run_path(
                str(self.attempt / "tools/trace_rank.py"), run_name="__main__"
            )
            callback = trace["Trace"]()
            trainer = Mock(
                global_rank=7, global_step=200, world_size=8, optimizers=[Mock()]
            )
            model = Mock()
            model.model.named_modules.return_value = []
            pairs = [dict(r, rank=7, crop=768) for r in grad_rows()]

            def pair_smoke(state, *args):
                state.grad_probe = Mock()
                state.grad_probe.finish_step.side_effect = pairs
                state.update_checks = []

            with patch.dict(
                callback.on_train_start.__globals__,
                instrument=Mock(),
                pair_smoke=pair_smoke,
            ):
                callback.on_train_start(trainer, model)
            install.assert_called_once_with(model, trainer)
            for i in range(5):
                callback.on_train_batch_start(trainer, model, None, i)
                trainer.global_step += 1
                callback.on_train_batch_end(trainer, model, None, None, i)
            with self.assertRaises(trace["PrefixComplete"]):
                callback.on_train_batch_start(trainer, model, None, 5)
            self.assertEqual(
                json.loads((directory / "update-checks.json").read_bytes()), pairs
            )
            self.assertEqual(
                json.loads((directory / "index-checks.json").read_bytes()), rows(7)
            )


if __name__ == "__main__":
    unittest.main()
