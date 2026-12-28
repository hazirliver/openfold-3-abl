"""Test rate definitions and keep synthetic precision trials isolated."""

import json
import subprocess
import unittest
from pathlib import Path

from scripts.openbind.profiling import bench_report, rerun
from scripts.openbind.profiling import gate_bench as gate


class Gate(unittest.TestCase):
    def test_baselines(self):
        row = dict(ms=dict.fromkeys(gate.ARMS, 1.0))
        row["ms"].update(eager=3.0, fused=1.5, fp8=2.0, fp8_mm=0.5)
        result = gate.summarize([row] * 24)
        self.assertEqual(result["fused"]["paired_saved_ms"], 1.5)
        self.assertEqual(result["fp8"]["paired_saved_ms"], -0.5)
        self.assertEqual(result["fp8"]["faster"], 0)
        self.assertEqual(result["fp8_mm"]["faster"], 24)
        self.assertEqual(result["cast"]["logical_gb_s"], 6 * gate.M * 128 / 1e6)
        row["ms"]["fp8"] = float("nan")
        with self.assertRaises(ValueError):
            gate.summarize([row] * 24)

    def test_receipts(self):
        folder = rerun.ROOT / "docs/research/profiling/hopper-20261228"
        for key in ("gate", "grad", "precise"):
            row = json.loads((folder / f"{key}.json").read_bytes())
            bench_report.validate(row, row["job"], row["manifest"])
            row["metrics"]["samples"][0]["order"].reverse()
            with self.assertRaises(ValueError):
                bench_report.validate(row, row["job"], row["manifest"])

    def test_factorial_and_revert(self):
        from scripts.openbind.profiling import gate_stack, gate_stack_probe

        gate_stack_probe.evidence()
        original = gate_stack.stack.dispatch
        with gate_stack.protocol():
            self.assertIs(gate_stack.stack.dispatch, gate_stack.dispatch)
            self.assertEqual(set(gate_stack.stack.KEEP.values()), {0})
            for i in range(2, 14, 4):
                for col in zip(*gate_stack.stack.ORDERS[i : i + 4], strict=True):
                    self.assertEqual(set(col), {"0", "gate", "split", "both"})
        self.assertIs(gate_stack.stack.dispatch, original)

    def test_single_device(self):
        path = Path(gate.__file__).with_name("flat_bench.sh")
        for mode, gpu, valid in (
            (["--gate"], 1, True),
            (["--gate"], 8, False),
            ([], 1, False),
            (["--warm"], 1, False),
        ):
            proc = subprocess.run(
                [
                    "bash",
                    str(path),
                    *mode,
                    "dry",
                    "repeat-fixture1",
                    str(gpu),
                    "worker-0",
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(proc.returncode == 0, valid)
            if valid:
                self.assertRegex(proc.stdout, r"gate_bench, 1x1, [a-f0-9]{64}")


if __name__ == "__main__":
    unittest.main()
