"""Check per-width timing reconciliation and wheel bindings."""

import unittest
from copy import deepcopy

from scripts.openbind.profiling import stack_trimul as s
from scripts.openbind.profiling import test_tpf_trimul as trial
from scripts.openbind.profiling import test_tpf_trimul_joint as joint


class TriMul(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = s.read("stack-compile-768-kernels")
        cls.data = s.read("stack-trimul-768-trace")

    def test_reconcile(self):
        table = s.costs(self.data, self.ref)
        self.assertEqual(len(table), 8)
        self.assertAlmostEqual(table[128, "output"]["per_call_us"], 567.852, places=3)
        self.assertAlmostEqual(table[128, "output"]["per_update"], 63856 / 180)
        self.assertEqual(table[64, "gate"]["calls"], 80)
        self.assertIn("620.58 ms/update", s.report())

    def test_reject_unbalanced(self):
        for change in (
            lambda d: d["rows"].pop(),
            lambda d: d["bindings"]["output"].update(symbol_sha256="1" * 64),
            lambda d: d["rows"][0].update(width=128),
            lambda d: d["rows"][0].update(solo_ns=1),
            lambda d: d["rows"][0].update(calls=0),
            lambda d: d["rows"][0]["geometry"].__setitem__(3, 128),
        ):
            bad = deepcopy(self.data)
            change(bad)
            with self.assertRaises(ValueError):
                s.validate(bad, self.ref)

    def test_emit(self):
        code = s.emit(self.ref)
        compile(code, "<offline>", "exec")
        self.assertIn("mode=ro&immutable=1", code)
        self.assertIn("data = measure(db,expected)", code)

    def test_combined(self):
        obj = joint.fixture()
        obj.update(
            job_id=9708,
            experiment="tpf-trimul-joint",
            manifest_sha256="c1b4a36d617c9068f64bd3b335a218dcd817311fe460b512f953a77cb7298504",
        )
        check = "\n".join(s.combined(obj))
        self.assertIn("| Output alone | 40/40 | 40/40 | +53.21", check)
        self.assertIn("Eligible for a live parity check.", check)
        obj["input_machine"]["input"].update(LDL=7)
        obj["eligible"] = False
        self.assertIn("Hold the combined change.", "\n".join(s.combined(obj)))

    def test_output_and_complete_savings_overlap(self):
        obj = trial.fixture()
        obj.update(
            job_id=9707,
            experiment="tpf-trimul",
            manifest_sha256="e0dbbfc8a3b381e01653a3441407431e2b164a0c36c4351d8ec820ed3bbac9bb",
        )
        text = "\n".join(s.synthetic(obj, 63856 / 180))
        self.assertIn("| wheel | +35.48 | +35.48 | +35.48 | +35.48 |", text)
        obj["machine"]["wheel"]["LDGSTS"] = 999
        with self.assertRaises(ValueError):
            s.synthetic(obj, 63856 / 180)
