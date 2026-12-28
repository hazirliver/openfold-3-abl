"""Synthetic CPython checks for the trainer-only GC timeline observer."""

import gc
import json
import os
import unittest
from copy import deepcopy
from time import monotonic_ns

from scripts.openbind.profiling import trainer_gc


class TrainerGCTest(unittest.TestCase):
    def probe(self, **kwargs):
        probe = trainer_gc.install(3, **kwargs)
        self.addCleanup(probe.remove)
        return probe

    def test_real_collections_timestamps_and_cleanup(self):
        policy = gc.isenabled(), gc.get_threshold()
        original = list(gc.callbacks)
        observed = []

        def witness(phase, info):
            observed.append((phase, info["generation"]))

        gc.callbacks.append(witness)
        self.addCleanup(gc.callbacks.remove, witness)
        probe = self.probe(last=202)

        def extra(phase, info):
            pass

        gc.callbacks.append(extra)
        self.addCleanup(gc.callbacks.remove, extra)
        gc.collect(0)
        boundary = monotonic_ns()
        # Simulate collection during construction of a boundary marker.
        cycle = []
        cycle.append(cycle)
        del cycle
        gc.collect(2)
        probe.boundary(201, boundary)
        last = monotonic_ns()
        gc.collect(1)
        probe.boundary(202, last)
        payload = json.loads(json.dumps(probe.finish()))
        probe.remove()
        self.assertEqual(gc.callbacks, [*original, witness, extra])
        self.assertEqual(policy, (gc.isenabled(), gc.get_threshold()))
        self.assertEqual(payload["boundaries"], [boundary, last])
        rows = trainer_gc.validate(payload, 3, last=202)
        self.assertGreaterEqual(len(rows), 2)
        self.assertIn(("stop", 2), observed)
        self.assertIn((201, 0), [(r["step"], r["generation"]) for r in rows])
        self.assertIn((202, 2), [(r["step"], r["generation"]) for r in rows])
        self.assertGreaterEqual(sum(r["collected"] for r in rows), 1)
        self.assertTrue(all(r["end"] <= last for r in rows))
        self.assertTrue(any(r["cpu"] > 0 for r in rows))
        with self.assertRaises(ValueError):
            probe.finish()

    def test_default_boundaries(self):
        probe = self.probe()
        for step in range(201, 401):
            probe.boundary(step, monotonic_ns())
        payload = probe.finish()
        self.assertEqual(len(payload["boundaries"]), 200)
        self.assertEqual(len(trainer_gc.validate(payload, 3)), payload["count"])

    def test_incomplete_and_overflow_fail_detached(self):
        original = list(gc.callbacks)
        for case in ("missing", "overflow", "orphan", "mismatch", "pending", "lost"):
            with self.subTest(case=case):
                probe = self.probe(last=201, capacity=1 if case == "overflow" else 64)
                if case != "missing":
                    if case == "overflow":
                        gc.collect(0)
                    probe.boundary(201, monotonic_ns())
                if case == "overflow":
                    gc.collect(1)
                elif case == "orphan":
                    gc.callbacks[-1]("stop", {"generation": 0})
                elif case == "lost":
                    gc.callbacks.pop()
                elif case in ("pending", "mismatch"):
                    gc.callbacks[-1]("start", {"generation": 0})
                    if case == "mismatch":
                        gc.callbacks[-1]("stop", {"generation": 1})
                with self.assertRaises(ValueError):
                    probe.finish()
                self.assertEqual(gc.callbacks, original)

    def test_bad_boundary_and_early_removal(self):
        original = list(gc.callbacks)
        probe = self.probe()
        with self.assertRaises(ValueError):
            probe.boundary(202, monotonic_ns())
        stamp = monotonic_ns()
        probe.boundary(201, stamp)
        with self.assertRaises(ValueError):
            probe.boundary(202, stamp)
        probe.remove()
        probe.remove()
        self.assertEqual(gc.callbacks, original)
        with self.assertRaises(ValueError):
            probe.finish()

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_child_ignores_inherited_callback(self):
        probe = self.probe(last=201)
        pid = os.fork()
        if not pid:
            status = 1
            try:
                initial = probe._count
                gc.collect(0)
                with self.assertRaises(ValueError):
                    probe.finish()
                status = int(probe._count != initial)
            finally:
                os._exit(status)
        self.assertEqual(os.waitpid(pid, 0)[1], 0)
        gc.collect(0)
        probe.boundary(201, monotonic_ns())
        self.assertGreater(probe.finish()["count"], 0)

    def test_corrupt_receipts(self):
        probe = self.probe(last=202)
        for step in (201, 202):
            gc.collect(0)
            probe.boundary(step, monotonic_ns())
        source = probe.finish()
        for header, row in (
            ({"count": 0}, {}),
            ({"boundaries": [1, 1]}, {}),
            ({"rank": 2}, {}),
            ({"capacity": True}, {}),
            ({}, {"step": 202}),
            ({}, {"rank": 2}),
            ({}, {"cpu": -1}),
            ({}, {"generation": 3}),
            ({}, {"collected": 1.0}),
            ({}, {"uncollectable": -1}),
            ({}, {"end": source["end"]}),
            ({}, {"start": 0}),
        ):
            with self.subTest(header=header, row=row):
                payload = deepcopy(source)
                payload.update(header)
                payload["events"][0].update(row)
                with self.assertRaises(ValueError):
                    trainer_gc.validate(payload, 3, last=202)


if __name__ == "__main__":
    unittest.main()
