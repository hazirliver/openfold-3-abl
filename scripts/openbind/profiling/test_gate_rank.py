"""Synthetic synchronous gate timing callbacks and eight-rank receipt checks."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts import openbind
from scripts.openbind.profiling import gate_fast, gate_rank, queue_thread, rerun
from scripts.openbind.profiling.test_gate_fast import example
from scripts.openbind.profiling.test_gate_trial import example as diagnostic
from scripts.openbind.profiling.test_queue_thread import record


def rows(rank, schedule=None):
    """Default to the one-recycle draws of the synthetic 9310 fixture."""
    if schedule is None:
        schedule = [1] * 200
    return [
        dict(rank=rank, step=step, proof=example(n))
        for step, n in enumerate(schedule, 201)
    ]


class Metrics:
    def on_train_start(self, trainer, pl_module):
        self.warmup = 20
        self.observer = object()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.microbatches = [
            dict(batch_idx=batch_idx, tokens=768, recycles=batch_idx % 4)
        ]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.step = trainer.global_step
        self.microbatches = []

    def on_exception(self, trainer, pl_module, exception):
        self.error = exception


class Callbacks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.attempt = self.root / "candidate/trial"
        self.attempt.mkdir(parents=True)
        self.out = self.attempt / "rank-3"
        self.trainer = SimpleNamespace(
            global_step=200, global_rank=3, local_rank=3, world_size=8
        )
        self.module = SimpleNamespace(model=object())
        self.metrics = SimpleNamespace(UpdateMetrics=Metrics)
        self.pilot = SimpleNamespace(main=self.fit)
        self.install = self.enterContext(patch.object(gate_fast, "install"))
        self.tracker = self.install.return_value
        self.schedule = list(range(4)) * 50
        self.tracker.close.side_effect = [r["proof"] for r in rows(3, self.schedule)]
        self.snapshots = record(3, 200)["resources"]
        self.usage = self.enterContext(
            patch.object(queue_thread, "usage", side_effect=self.snapshots)
        )
        self.enterContext(
            patch.object(queue_thread, "training_prefix", side_effect=AssertionError)
        )
        self.count = 200
        self.abort = None
        self.draw = {}

    def fit(self, path):
        self.assertEqual(path, Path("runner.yaml"))
        callback = self.callback = self.metrics.UpdateMetrics()
        callback.on_train_start(self.trainer, self.module)
        for i in range(self.count):
            callback.on_train_batch_start(self.trainer, self.module, None, i)
            callback.microbatches[0].update(self.draw)
            if i == 2 and self.abort in ("callback", "pilot"):
                error = RuntimeError("interrupted")
                if self.abort == "callback":
                    callback.on_exception(self.trainer, self.module, error)
                raise error
            self.trainer.global_step += 1
            callback.on_train_batch_end(self.trainer, self.module, None, None, i)
            self.assertEqual(callback.step, i + 201)
            self.assertEqual(callback.microbatches, [])
            self.assertFalse(any(self.out.iterdir()))
        if self.abort == "swallowed":
            callback.on_exception(self.trainer, self.module, RuntimeError())

    def execute(self, key="candidate-gated"):
        gate_rank.run(Path("runner.yaml"), 3, key, self.out, self.metrics, self.pilot)

    def resources(self):
        self.assertEqual(self.usage.call_args_list, [call(i) for i in (201, 220, 400)])
        self.assertEqual(
            json.loads((self.out / "resource-check.json").read_bytes()), self.snapshots
        )
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_unfused(self):
        self.execute("candidate-unfused")
        self.resources()
        self.install.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [self.out / "resource-check.json"])

    def test_gated(self):
        self.execute()
        self.resources()
        self.assertEqual(
            self.install.call_args_list, [call(self.module.model, crop=768)] * 200
        )
        self.assertEqual(self.tracker.close.call_count, 200)
        self.tracker.remove.assert_not_called()
        self.assertEqual(
            json.loads((self.out / "gate-coverage.json").read_bytes()),
            rows(3, self.schedule),
        )

    def aborted(self, mode):
        self.abort = mode
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.execute()
        self.assertEqual(self.tracker.close.call_count, 2)
        self.tracker.remove.assert_called_once_with()
        self.assertFalse(any(self.out.iterdir()))
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_callback_abort(self):
        self.aborted("callback")
        self.assertIsInstance(self.callback.error, RuntimeError)

    def test_pilot_abort(self):
        self.aborted("pilot")

    def test_swallowed_abort(self):
        self.abort = "swallowed"
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_invalid_close(self):
        self.tracker.close.side_effect = ValueError("incomplete coverage")
        with self.assertRaisesRegex(ValueError, "incomplete coverage"):
            self.execute()
        self.tracker.remove.assert_called_once_with()
        self.assertFalse(any(self.out.iterdir()))

    def test_recycle_disagreement(self):
        self.draw = dict(recycles=1)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_reject_diagnostic(self):
        self.tracker.close.side_effect = [diagnostic(0)]
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_wrong_role_placement_or_length(self):
        with self.assertRaises(ValueError):
            self.execute("candidate-receive")
        self.assertFalse(self.out.exists())
        self.trainer.local_rank = 1
        with self.assertRaises(ValueError):
            self.execute()
        self.install.assert_not_called()
        self.out.rmdir()
        self.trainer.local_rank = 3
        self.count = 199
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_plain_rejects_wrong_draw(self):
        self.draw = dict(tokens=384)
        with self.assertRaises(ValueError):
            self.execute("candidate-unfused")
        self.install.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_entry(self):
        env = dict(
            PAIR_ROOT=str(self.root),
            ATTEMPT=str(self.attempt),
            SLURM_PROCID="3",
            RUN_KEY="candidate-gated",
            MODE="off",
            STOP="400",
            OF3_OBSERVE=str(self.root / "observations/candidate-gated"),
        )
        entry = Path(gate_rank.__file__)
        files = {
            "gate_rank_sha256": entry,
            "gate_fast_sha256": Path(gate_fast.__file__),
            "gate_trial_sha256": Path(gate_fast.trial.__file__),
            "gate_kernel_sha256": entry.with_name("gate_bf16.py"),
        }
        plan = {k: rerun.sha(path) for k, path in files.items()} | {"case": "gate-pair"}
        location = self.root / "plan.json"
        validate = Mock()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", [str(entry), "runner.yaml"]),
            patch.object(openbind, "metrics", self.metrics, create=True),
            patch.object(openbind, "pilot_rank", self.pilot, create=True),
            patch.multiple(
                rerun,
                create=True,
                validate_gate_pair=validate,
                GATE_KEYS=gate_rank.KEYS,
            ),
        ):
            for field in files:
                location.write_text(json.dumps(plan | {field: "0" * 64}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    runpy.run_path(str(entry), run_name="__main__")
            location.write_text(json.dumps(plan))
            for override in (
                dict(MODE="markers"),
                dict(STOP="205"),
                dict(OF3_OBSERVE="other"),
                dict(RUN_KEY="candidate-packed"),
                dict(OF3_REPLAY="1"),
                dict(OF3_OUTER_ONLY="1"),
                dict(ATTEMPT=str(self.root / "baseline/trial")),
            ):
                with (
                    self.subTest(override=override),
                    patch.dict(os.environ, override),
                    self.assertRaises(ValueError),
                ):
                    runpy.run_path(str(entry), run_name="__main__")
            validate.reset_mock()
            runpy.run_path(str(entry), run_name="__main__")
            validate.assert_called_once_with(plan)
        self.resources()


class Coverage(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rank in range(8):
            directory = self.folder / f"rank-{rank}"
            directory.mkdir()
            (directory / "resource-check.json").write_text(
                json.dumps(record(rank, 200)["resources"])
            )

    def write(self, schedule=None):
        for rank in range(8):
            path = self.folder / f"rank-{rank}/gate-coverage.json"
            path.write_text(json.dumps(rows(rank, schedule)))
        return path

    def test_aggregate(self):
        stock = gate_rank.coverage(self.folder, False)
        self.assertEqual(
            stock,
            dict(
                ranks=8,
                updates=200,
                rank_updates=0,
                snapshots=24,
                recycles=0,
                no_grad=0,
                forward=0,
                recompute=0,
                backward=0,
                fused_calls=0,
                grad_dense=0,
            ),
        )
        with self.assertRaises(ValueError):
            gate_rank.coverage(self.folder, True)
        self.write(list(range(4)) * 50)
        self.assertEqual(
            gate_rank.coverage(self.folder, True),
            dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                snapshots=24,
                recycles=2400,
                no_grad=124800,
                forward=83200,
                recompute=83200,
                backward=83200,
                fused_calls=291200,
                grad_dense=83200,
            ),
        )
        with self.assertRaises(ValueError):
            gate_rank.coverage(self.folder, False)

    def test_order_and_proofs(self):
        path = self.write()
        valid = rows(7)
        for bad in (
            valid[:-1],
            valid[::-1],
            valid + [valid[-1]],
            [*valid[:-1], dict(valid[-1], rank=3)],
            [*valid[:-1], dict(valid[-1], step=400.0)],
            [*valid[:-1], dict(valid[-1], extra=1)],
            [*valid[:-1], dict(valid[-1], proof=example(2))],
            [*valid[:-1], dict(valid[-1], proof=diagnostic())],
            [*valid[:-1], dict(valid[-1], proof=example() | {"backward": 51})],
        ):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                gate_rank.coverage(self.folder, True)

    def test_extras_and_resources(self):
        for extra in ("rank-0/receiver.json", "rank-1/gate-checks.json", "rank-8"):
            path = self.folder / extra
            path.touch()
            with self.assertRaises(ValueError):
                gate_rank.coverage(self.folder, False)
            path.unlink()
        path = self.folder / "rank-3/resource-check.json"
        path.write_text(json.dumps(record(3, 44)["resources"]))
        with self.assertRaises(ValueError):
            gate_rank.coverage(self.folder, False)

    def test_linked_proofs(self):
        path = self.write()
        for item in (path, path.with_name("resource-check.json"), path.parent):
            target = item.rename(self.folder / "saved")
            item.symlink_to(target)
            with self.assertRaises(ValueError):
                gate_rank.coverage(self.folder, True)
            item.unlink()
            target.rename(item)


if __name__ == "__main__":
    unittest.main()
