"""Check projection routing, eligibility and reuse of the verified stock rebuild."""

import unittest
from collections import Counter
from copy import deepcopy

from scripts.openbind.profiling import test_tpf_trimul as one
from scripts.openbind.profiling import tpf_trimul_joint as joint


def fixture():
    ref = one.fixture()
    outputs = ref["machine"]
    outputs["wide"].update(HMMA=128, LDL=0, STL=0, stack=0)
    inputs = {
        k: dict(outputs["wheel"], stack=40, LDL=3, STL=5, LDGSTS=0, HMMA=460)
        for k in ("wheel", "stock", "input")
    }
    inputs["input"].update(stack=0, LDL=0, STL=0, HMMA=160)
    samples = {}
    for arm in joint.ARMS:
        i, o = joint.ROUTES[arm]
        a = 0.15 if i == "input" else 0
        b = 0.15 if o == "wide" else 0
        samples[arm] = [[0.85 - a, 2.0 - a - b, 5.0 - a - b] for _ in joint.SERIES]
    return deepcopy(
        dict(
            **joint.PROTOCOL,
            input_machine=inputs,
            output_machine=outputs,
            binary_sha256=dict(ref["binary_sha256"], input="c" * 64),
            tools=ref["tools"],
            samples_ms=samples,
            statistics=joint.compare(samples),
            eligible=True,
        )
    )


class Combined(unittest.TestCase):
    def test_balanced(self):
        for direction in (False, True):
            rows = [order for flag, order in joint.SERIES if flag is direction]
            self.assertEqual(len(rows), 20)
            for col in zip(*rows, strict=True):
                self.assertEqual(Counter(col), dict.fromkeys(joint.ARMS, 4))
        obj = joint.validate(fixture())
        stats = obj["statistics"]
        self.assertAlmostEqual(
            stats["joint"]["wheel"]["projected_ms"], 0.30 * 63856 / 180
        )
        self.assertAlmostEqual(
            stats["joint"]["wide"]["projected_ms"], 0.15 * 63856 / 180
        )
        self.assertEqual(stats["joint"]["input"]["wins"], [0, 40, 40])

    def test_reject(self):
        for change in (
            lambda x: x["routes"]["joint"].reverse(),
            lambda x: x["binary_sha256"].update(input=joint.out.WHEEL),
            lambda x: x.update(eligible=False),
            lambda x: x["statistics"]["joint"]["wheel"].update(projected_ms=42),
            lambda x: x["samples_ms"]["stock"].pop(),
            lambda x: x["samples_ms"]["input"][0].__setitem__(1, float("inf")),
            lambda x: x["input_machine"]["wheel"].update(LDGSTS=2),
        ):
            obj = fixture()
            change(obj)
            with self.assertRaises(ValueError):
                joint.validate(obj)

    def test_record_negative(self):
        obj = fixture()
        obj["input_machine"]["input"].update(stack=4, LDL=1)
        obj["eligible"] = False
        joint.validate(obj)
        obj = fixture()
        obj["samples_ms"]["joint"] = obj["samples_ms"]["wide"]
        obj["statistics"] = joint.compare(obj["samples_ms"])
        obj["eligible"] = False
        joint.validate(obj)
