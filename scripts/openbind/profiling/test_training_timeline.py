"""Verify the instrumentation boundaries without tracing a live training job."""

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import timeline_768 as replay
from scripts.openbind.profiling import training_timeline as probe


class Profile(unittest.TestCase):
    def test_exec_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(SLURM_JOB_ID="123", ATTEMPT=tmp)
            args = ["rank.py", "runner.yaml"]
            with patch.object(os, "execvpe") as launch:
                probe.profiler(7, args, env)
                name, command, child = launch.call_args.args
                self.assertEqual(name, "nsys")
                self.assertIn("--cuda-graph-trace=node", command)
                self.assertEqual(command[-3:], [sys.executable, *args])
                self.assertNotIn(probe.ENV, env)
                probe.profiler(7, args, child)
                launch.assert_called_once()
                with self.assertRaises(ValueError):
                    probe.profiler(6, args, child)
                (Path(tmp) / "timeline-7.sqlite").touch()
                with self.assertRaises(ValueError):
                    probe.profiler(7, args, env)

    def test_recompute_pairs_are_per_closure(self):
        events, saved = [], []

        @contextmanager
        def label(name):
            events.append(name)
            yield

        def keep(f, x, **options):
            saved.append(f)
            return f(x)

        obs = SimpleNamespace(range=label, capturing=False, sequence=0)
        get = probe._checkpoint(lambda: keep, obs)
        self.assertIs(get(), keep)
        obs.capturing = True
        checkpoint = get()
        for x in (1, 2):
            self.assertEqual(checkpoint(lambda v: v * 3, x, use_reentrant=False), x * 3)
        for f in reversed(saved):
            self.assertEqual(f(2), 6)
        self.assertEqual(
            events,
            [
                "checkpoint/1/forward",
                "checkpoint/2/forward",
                "checkpoint/2/recompute",
                "checkpoint/1/recompute",
            ],
        )

    def test_guarded_capture_and_only_one_autograd_trace(self):
        state = []

        @contextmanager
        def tags(record_shapes=False):
            self.assertTrue(record_shapes)
            state.append(("begin", observer.step))
            yield
            state.append(("end", observer.step))

        api = SimpleNamespace(
            cudaProfilerStart=lambda: state.append(("start", observer.step)),
            cudaProfilerStop=lambda: state.append(("stop", observer.step)),
        )
        cuda = SimpleNamespace(
            cudart=lambda: api,
            check_error=lambda _: None,
            memory_stats=lambda: {
                "allocated_bytes.all.current": 1,
                "allocated_bytes.all.peak": 3,
                "reserved_bytes.all.current": 4,
                "num_alloc_retries": 0,
            },
        )
        autograd = SimpleNamespace(profiler=SimpleNamespace(emit_nvtx=tags))
        with patch.dict(sys.modules, torch=SimpleNamespace(autograd=autograd)):
            for rank in range(8):
                state.clear()
                observer = probe.Timeline(rank, cuda)
                for step in range(201, 401):
                    observer.advance(step)
                self.assertEqual(len(observer.rows), 200)
                self.assertEqual(state[0], ("start", 232))
                self.assertEqual(state[-1], ("stop", {0: 238, 3: 245}.get(rank, 234)))
                self.assertEqual(
                    state[1:-1], [("begin", 233), ("end", 233)] if rank == 3 else []
                )
                self.assertFalse(observer.capturing)
                with self.assertRaises(ValueError):
                    observer.advance(400)

    def test_rehearsal_separates_clean_and_instrumented_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = replay.stage(Path(tmp).resolve() / "pilot")
            _, _, plan = replay.prepare(folder, "worker-8")
            self.assertEqual(plan["timeline_sha256"], replay.TIMELINE)
            self.assertNotEqual(replay.HELPERS, replay.clean.HELPERS)
            self.assertEqual(
                plan["manifests"]["candidate/core"], replay.clean.stage.smoke.CORE
            )
            self.assertEqual(plan["jobs"][0][1], "candidate-joint-tiles")
