"""Offline rehearsal of the private 16-rank, five-update indexing check."""

import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import openbind
from scripts.openbind.profiling import index16_smoke as smoke
from scripts.openbind.profiling import (
    rerun,
    stack16,
    test_stack16,
    verify_index_batch,
    verify_pair_grad,
)
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_proof import rows
from scripts.openbind.profiling.test_stack16_delivery import ArchiveJob

JOB = 9900
TOOLS = Path("candidate/src/scripts/openbind/profiling")


def fixture(stage, job, dry=None):
    """Adapt the stock fixture before the first submission or attempt exists."""

    def before_submit(path, value):
        if path.name == "plan.json":
            smoke.adapt(path.parent, value)
            if dry is not None:
                shutil.copytree(path.parent, dry)
        write(path, value)

    with patch.object(test_stack16, "write", before_submit):
        root, folder, run = test_stack16.campaign_fixture(stage, job)
    dispatch = run / "dispatch.json"
    write(dispatch, read(dispatch) | {rerun.INDEX_CALL: 4})
    for rank in stack16.RANKS:
        write(folder / f"rank-{rank}/index-checks.json", rows(rank))
    return root, folder, run


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.reference = test_stack16.stage_fixture(cls.stage)
        cls.dry = cls.stage / "dry"
        cls.root, cls.folder, cls.run_dir = fixture(cls.stage, JOB, cls.dry)
        cls.plan = read(cls.root / "plan.json")
        cls.env = dict(
            PAIR_ROOT=str(cls.root),
            STAGE=str(cls.stage),
            ATTEMPT=str(cls.folder),
            MODE="markers",
            RUN_KEY="candidate-smoke",
            SLURM_PROCID="15",
            STOP="205",
            FIRST="202",
            LAST="204",
            DETAIL_RANK="0",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            ARM="turbo",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            OF3_PER_NODE="8",
            OF3_NODES="2",
            OF3_AUDIT_RANKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="16",
        )

    def test_launch_dry(self):
        result = subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=self.dry,
            env=dict(PATH=os.environ["PATH"], PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.dry / "submission/ids").read_text().splitlines(),
            ["candidate candidate-smoke 100"],
        )
        (command,) = (self.dry / "submission/commands").read_text().splitlines()
        for value in (
            "-N2 -n16 --ntasks-per-node=8",
            "-t 00:20:00",
            "turbo-768-markers",
        ):
            self.assertIn(value, command)
        folder = stack16.compare_runs.attempt(self.dry, "candidate", "candidate-smoke")
        self.assertEqual(
            (folder / "config").read_text().strip(), "turbo 768 markers 202 204 205 0"
        )
        for name in ("prefix.py", "trace_rank.py", "verify_index_batch.py"):
            self.assertEqual(
                rerun.sha(folder / "tools" / name), rerun.sha(self.root / TOOLS / name)
            )

    def test_plan(self):
        smoke.validate_plan(self.plan)
        self.assertIs(self.plan["stack16_index"], True)
        self.assertNotIn("stack_index_check", self.plan)
        self.assertEqual(
            self.plan["expected_calls"],
            [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.INDEX_CALL],
        )
        base = smoke.normalized(self.plan)
        rerun.validate_stack16(base)
        with self.assertRaises(ValueError):
            rerun.validate_stack16(self.plan)
        for change in (
            dict(stack16_index=1),
            dict(stack_index_check=True),
            dict(stack_loop=True),
            dict(train_seed=43),
            dict(nodes=1),
            dict(audit_job=8050),
            dict(parent_job=8051),
            dict(stop=206),
            dict(patch_sha256=base["patch_sha256"]),
            dict(changes=base["changes"]),
            dict(manifests=base["manifests"]),
            dict(expected_calls=base["expected_calls"]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                smoke.validate_plan(self.plan | change)
        with self.assertRaises(ValueError):
            smoke.adapt(self.root, base)

    def test_dispatch(self):
        calls = read(self.run_dir / "dispatch.json")
        base, projected = smoke.projected(self.plan, calls)
        self.assertEqual(base, smoke.normalized(self.plan))
        del calls[rerun.INDEX_CALL]
        self.assertEqual(projected, calls)
        with self.assertRaises(ValueError):
            smoke.projected(self.plan, calls)
        for bad in (True, 4.0, 0, -2, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                smoke.projected(self.plan, calls | {rerun.INDEX_CALL: bad})

    def prefix(self):
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                "-m",
                "scripts.openbind.profiling.prefix",
                self.run_dir,
                self.stage / "audit-8432",
                self.reference,
            ],
            cwd=self.root / "candidate/src",
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_prefix(self):
        result = self.prefix()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), read(self.folder / "prefix.json"))

    def test_extract(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            input=(
                "import json, sys\n"
                "from pathlib import Path\n"
                "from scripts.openbind.profiling.index16_smoke import extract\n"
                "data = extract(Path.cwd(), int(sys.argv[1]))\n"
                "print(json.dumps(data, allow_nan=False))"
            ),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in ("private", "example", "sha256", str(self.stage)):
            self.assertNotIn(token, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data, smoke.extract(self.root, JOB))
        self.assertEqual(data["per_rank"], [rows(r) for r in stack16.RANKS])
        self.assertEqual(data["index"]["calls"], 80)
        self.assertEqual(data["index"]["batch_calls"], 80)
        self.assertEqual(data["index"]["batch_fallbacks"], 80)
        self.assertEqual(data["first_calls"], 4)
        self.assertEqual(data["matched_samples"], 80)
        self.assertEqual(data["chunk_checks"], 80)
        self.assertEqual(data["compiled_calls"], 2560)
        self.assertEqual(data["backward_checks"], 12480)
        self.assertEqual(data["graphs_per_rank"], 1)
        self.assertNotIn("seconds_per_update", data)
        self.assertNotIn("optimizer", data)
        with self.assertRaises(ValueError):
            smoke.extract(self.root, JOB + 1)

    def test_reference(self):
        _, _, prior = test_stack16.campaign_fixture(self.stage, ArchiveJob(9367))
        test_stack16.campaign_fixture(self.stage, ArchiveJob(9368), prior)
        entry = self.root / TOOLS / "index16_smoke.py"
        result = subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            input=entry.read_text(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads(result.stdout)
        self.assertEqual(info["reference_jobs"], [9367, 9368])
        self.assertEqual(info["matched_prefix_heights"], 80)
        path = self.run_dir / "runner.yaml"
        with replaced(path, "  seed: 42", "  seed: 43"), self.assertRaises(ValueError):
            smoke.compare_reference(self.root, JOB)

    def test_incomplete_index(self):
        path = self.folder / "rank-15/index-checks.json"
        try:
            write(path, rows(15)[:-1])
            result = self.prefix()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            with self.assertRaises(ValueError):
                smoke.extract(self.root, JOB)
        finally:
            write(path, rows(15))

    def test_tampered_receipts(self):
        for path, before, after in (
            (
                self.run_dir / "dispatch.json",
                f'"{rerun.INDEX_CALL}": 4',
                f'"{rerun.INDEX_CALL}": 6',
            ),
            (
                self.folder / "rank-15/index-checks.json",
                '"rng_equal": 1',
                '"rng_equal": 0',
            ),
            (
                self.folder / "rank-15/update-checks.json",
                '"calls": 156',
                '"calls": 155',
            ),
            (
                self.run_dir / "chunk-00015.json",
                '"rng_equal": true',
                '"rng_equal": false',
            ),
            (
                self.root / TOOLS / "verify_index_batch.py",
                "def validate",
                "def invalid",
            ),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.prefix()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                with self.assertRaises(ValueError):
                    smoke.extract(self.root, JOB)

    def test_trace_keeps_both_receipts(self):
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
        pairs = read(self.folder / "rank-15/update-checks.json")
        with (
            patch.dict(os.environ, self.env | dict(OUT=str(directory)), clear=True),
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", ["trace_rank.py", "synthetic"]),
            patch.object(
                openbind, "metrics", SimpleNamespace(UpdateMetrics=Metrics), create=True
            ),
            patch.object(openbind, "pilot_rank", Mock(), create=True),
            patch.object(
                verify_index_batch, "install", return_value=rows(15)
            ) as install,
            patch.object(verify_pair_grad, "install") as gradients,
        ):
            gradients.return_value.finish_step.side_effect = pairs
            trace = runpy.run_path(
                str(self.root / TOOLS / "trace_rank.py"), run_name="__main__"
            )
            callback = trace["Trace"]()
            trainer = Mock(
                global_rank=15, global_step=200, world_size=16, optimizers=[Mock()]
            )
            model = Mock()
            model.model.named_modules.return_value = []
            with patch.dict(callback.on_train_start.__globals__, instrument=Mock()):
                callback.on_train_start(trainer, model)
            gradients.assert_called_once_with(15)
            install.assert_called_once_with(model, trainer)
            for step in range(5):
                callback.on_train_batch_start(trainer, model, None, step)
                trainer.global_step += 1
                callback.on_train_batch_end(trainer, model, None, None, step)
            with self.assertRaises(trace["PrefixComplete"]):
                callback.on_train_batch_start(trainer, model, None, 5)
            self.assertEqual(read(directory / "index-checks.json"), rows(15))
            self.assertEqual(read(directory / "update-checks.json"), pairs)
