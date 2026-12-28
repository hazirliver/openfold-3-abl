"""Check the streamed reader, public reconciliation and report."""

import json
import unittest
from copy import deepcopy

from scripts.openbind.profiling import phase_followup as follow


class TestFollowup(unittest.TestCase):
    def test_stdin(self):
        code = follow.emit()
        self.assertEqual(code.count("def extract("), 1)
        self.assertIn("def diagnose(", code)
        self.assertIn("def skew(", code)
        compile(code, "<private-reader>", "exec")

    def test_archived(self):
        path = follow.ROOT / "stack-compile-768-followup.json"
        data = json.loads(path.read_bytes())
        proof = json.loads((path.parent / "stack-compile-768-phases.json").read_bytes())
        source = dict(proof=proof, **data)
        self.assertEqual(follow.validate(source, proof), data)
        self.assertEqual(694, round(data["arrivals"]["latest_minus_mean_ms"]))
        for key, field in (
            ("arrivals", "spread_ms"),
            ("arrivals", "latest_minus_mean_ms"),
            ("lag", "fit_ranks"),
        ):
            q = deepcopy(source)
            q[key][field] += 1
            with self.assertRaises(ValueError):
                follow.validate(q, proof)
        q = deepcopy(source)
        q["lag"]["private"] = "invalid"
        with self.assertRaises(ValueError):
            follow.validate(q, proof)
        self.assertIn("1,290.9 ms", follow.report())

    def test_two_hosts_if_installed(self):
        if (follow.ROOT / "stack-compile-768-followup-2x4.json").is_file():
            self.assertIn("48 node-update windows", follow.report("-2x4"))
