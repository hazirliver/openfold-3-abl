"""Test event timing summaries and synthetic H100 probe checks without CUDA."""

import unittest
from collections import Counter
from copy import deepcopy

from scripts.openbind.profiling import tpf_trimul as p


def fixture():
    samples = {
        k: [[0.6 - d, 0.5 - d, 2.0 - d, 6.0 - d] for _ in p.ORDERS]
        for k, d in zip(p.ARMS, (0, 0.01, 0.1), strict=True)
    }
    machine = dict(
        registers=128,
        stack=272,
        HMMA=156,
        LDL=62,
        STL=61,
        LDGSTS=2,
        HGMMA=0,
        static_shared=1024,
        local=0,
    )
    return deepcopy(
        dict(
            **p.PROTOCOL,
            samples_ms=samples,
            **p.summary(samples),
            tools=dict(nvcc="13.0.88", cuobjdump="13.0.85"),
            binary_sha256=dict(wheel=p.WHEEL, stock="a" * 64, wide="b" * 64),
            machine={k: machine.copy() for k in p.ARMS},
        )
    )


class Probe(unittest.TestCase):
    def test_runs(self):
        value = p.validate(fixture())
        self.assertEqual(value["paired"]["wheel"]["wins"], [24] * 4)
        self.assertAlmostEqual(value["paired"]["stock"]["median_saved_us"][3], 90)
        for start in (0, 6):
            counts = Counter(
                tuple(v)
                for i, v in enumerate(value["orders"])
                if i // 6 % 2 == start // 6
            )
            self.assertEqual(len(counts), 6)
            self.assertEqual(set(counts.values()), {2})

    def test_reject(self):
        for change in (
            lambda v: v["samples_ms"]["stock"].pop(),
            lambda v: v["checks"].update(bitwise=False),
            lambda v: v["machine"]["wheel"].update(LDL=3),
            lambda v: v["binary_sha256"].update(wide=p.WHEEL),
            lambda v: v["samples_ms"]["wheel"][1].__setitem__(0, float("nan")),
            lambda v: v["orders"][0].reverse(),
            lambda v: v["paired"]["wheel"]["wins"].__setitem__(0, 1),
            lambda v: v["median_ms"]["wide"].pop(),
        ):
            value = fixture()
            change(value)
            with self.assertRaises(ValueError):
                p.validate(value)

    def test_machine(self):
        name = "_Z" + p.variant.KERNEL + "v"
        dump = (
            "arch = sm_90a\nFunction : " + name + "\n"
            "HMMA.16816.F32.BF16 R0\nLDGSTS.E.128\nSTL.128\n"
        )
        usage = f"Function {name}:\n REG:125 STACK:0 SHARED:1024 LOCAL:0"
        m = p.machine(dump, usage, "wide")
        self.assertEqual((m["LDGSTS"], m["LDL"], m["STL"], m["HMMA"]), (1, 0, 1, 1))
        for invalid in (dump + dump, dump.replace("sm_90a", "sm_80")):
            with self.assertRaises(ValueError):
                p.machine(invalid, usage, "wide")
