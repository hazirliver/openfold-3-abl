"""Check exclusive phase accounting, calibrated arrivals and export pins."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import index_phase_windows as audit
from scripts.openbind.profiling import test_index_adds_clock as support


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(support.IndexedAddsClock):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        Fixture.reader = audit.emit(100)
        child = Fixture().read()
        if child.returncode:
            raise AssertionError(child.stderr)
        row = json.loads(child.stdout)
        cls.data = row.pop("windows")
        cls.ref = audit.latest.validate(row, 100, fixture=True)

    def test_coverage(self):
        self.assertIs(audit.reconcile(self.data, self.ref), self.data)
        matrix = self.data["intervals_ns"]
        self.assertEqual(matrix["adam"][0], [0] * 8)
        self.assertEqual(matrix["adam"][-1], [15_000_000] * 8)
        self.assertNotIn(audit.SYNC, matrix)
        self.assertNotIn("host_ns", json.dumps(self.data))

    def test_rank_reordering_preserving_phase_total(self):
        adjusted = deepcopy(self.data)
        row = adjusted["intervals_ns"]["unassigned"][7]
        row[1] += 100
        row[3] -= 100
        self.assertGreater(row[3], 0)
        with self.assertRaises(ValueError):
            audit.reconcile(adjusted, self.ref)

    def test_change(self):
        for transform in (
            lambda x: x["period_ns"].pop(),
            lambda x: x["active_s"]["adam"].__setitem__(1, 0),
            lambda x: x["phases"]["unassigned"].update(samples=0),
            lambda x: x["intervals_ns"]["backward"][0].pop(),
            lambda x: x["intervals_ns"].pop("loss"),
            lambda x: x["intervals_ns"]["index_call"][4].__setitem__(3, False),
        ):
            row = deepcopy(self.data)
            transform(row)
            with self.assertRaises(ValueError):
                audit.reconcile(row, self.ref)

    def test_pin_and_source(self):
        raw = dict(self.ref, windows=self.data)
        with (
            patch.object(audit, "reference", return_value=self.ref),
            patch.dict(audit.PINS, {100: ""}),
        ):
            result = audit.extract(raw, 100, candidate=True)
            with self.assertRaises(ValueError):
                audit.extract(raw, 100)
            with patch.dict(audit.PINS, {100: audit.digest(result)}):
                self.assertEqual(audit.extract(raw, 100), result)
                with self.assertRaises(ValueError):
                    audit.extract(dict(raw, job=101), 100)
                changed = deepcopy(raw)
                changed["windows"]["phases"]["adam"]["segments"] += 1
                with self.assertRaises(ValueError):
                    audit.extract(changed, 100, candidate=True)

    def test_prior_clocks_and_emitter(self):
        for job in audit.JOBS:
            self.assertEqual(audit.reference(job)["job"], job)
            self.assertIn("windows=windows(folder, records, proof)", audit.emit(job))
        with self.assertRaises(ValueError):
            audit.emit(9719)
