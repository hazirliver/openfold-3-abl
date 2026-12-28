"""Check the phase-only integration without requiring a GPU or a training run."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.openbind.profiling import monitor
from scripts.openbind.profiling.test_phase_clock import example


def phase_state():
    env = dict(OUT=".", SLURM_PROCID="3", MODE="markers", RUN_KEY="candidate-phases")
    with patch.dict(os.environ, env), patch.dict(sys.modules, torch=MagicMock()):
        path = Path(__file__).with_name("trace_rank.py")
        return runpy.run_path(str(path))["instrument"].__globals__


class TestPhaseCapture(unittest.TestCase):
    def test_selective_events(self):
        timer = MagicMock()
        state = phase_state()
        state["phase_timer"] = timer
        model = SimpleNamespace(
            forward=lambda n: 2 * n, inner=lambda: 0, reduce=lambda: 0
        )
        inner, reduce = model.inner, model.reduce
        state["instrument"](model, "inner", "loss", deep=True)
        state["instrument"](model, "reduce")
        state["instrument"](model, "forward", "pairformer_stack")
        self.assertIs(model.inner, inner)
        self.assertIs(model.reduce, reduce)
        for step in range(201, 246):
            state["step"] = step
            self.assertEqual(model.forward(step), 2 * step)
        self.assertEqual(
            [c.args for c in timer.span.call_args_list],
            [(n, "pairformer_stack") for n in range(221, 245)],
        )
        self.assertEqual(timer.span.return_value.__exit__.call_count, 24)
        self.assertEqual(state["events"], [])

    def test_commit_before_prefix_exit(self):
        class Dispatch:
            chunk_smoke = False

        module = SimpleNamespace(DispatchCounts=Dispatch)
        dispatch = Dispatch()
        observer = MagicMock()
        timer = MagicMock()
        state = phase_state()
        dispatch.chunk_rows = [{"step": n} for n in range(201, 245)]
        trainer = SimpleNamespace(global_rank=3, callbacks=[object(), dispatch])
        obs = SimpleNamespace(observer=observer, phase_receipt=example())
        observer.boundaries = [(n, float(n)) for n in range(200, 245)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"scripts.openbind.dispatch": module}),
        ):
            folder = Path(tmp)
            dispatch.chunk_observer = timer
            dispatch.path = folder / "dispatch.json"
            observer.directory = folder
            dispatch.chunk_smoke = True
            with self.assertRaises(ValueError):
                state["finish_phases"](obs, trainer)
            self.assertFalse(list(folder.iterdir()))
            dispatch.chunk_smoke = False
            state["finish_phases"](obs, trainer)
            self.assertEqual(
                json.loads((folder / "chunk-00003.json").read_bytes()),
                dispatch.chunk_rows,
            )
            self.assertEqual(
                json.loads((folder / "phase-00003.json").read_bytes()),
                obs.phase_receipt,
            )
            observer.finish.assert_called_once_with()
            timer.remove.assert_called_once_with()
            self.assertIsNone(obs.observer)
            self.assertIsNone(dispatch.chunk_observer)

    def test_monitor_cadence(self):
        nv = MagicMock()
        nv.nvmlDeviceGetUUID.return_value = "GPU-test"
        nv.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(
            gpu=99, memory=48
        )
        nv.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(used=2**32)
        for attr in (
            "TotalEnergyConsumption",
            "PowerUsage",
            "Temperature",
            "ClockInfo",
            "CurrentClocksEventReasons",
            "EnforcedPowerLimit",
        ):
            getattr(nv, "nvmlDeviceGet" + attr).return_value = 42
        nv.NVMLError_NotSupported = nv.NVMLError_FunctionNotFound = IOError
        for key, interval in (("candidate-phases", 0.1), ("candidate-1", 2.0)):
            with (
                self.subTest(key=key),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, SLURM_LOCALID="0", RUN_KEY=key),
                patch.dict(sys.modules, pynvml=nv),
                patch.object(monitor, "host", return_value={"host": 1}),
                patch.object(
                    monitor.select, "select", return_value=([1], [], [])
                ) as wait,
                redirect_stdout(io.StringIO()),
            ):
                path = Path(tmp) / "sensor"
                monitor.sample("GPU-test", path)
                self.assertEqual(wait.call_args.args[-1], interval)
                rows = [json.loads(x) for x in path.read_text().splitlines()]
                self.assertEqual(len(rows), 2)
                self.assertEqual("host" in rows[0], interval == 2.0)
