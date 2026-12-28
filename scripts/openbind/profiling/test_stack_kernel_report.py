"""Check the public Markdown against a synthetic overlapping rank-zero trace."""

import json
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_kernel_report as report
    from scripts.openbind.profiling import test_stack_kernels as sample
else:
    import stack_kernel_report as report
    import test_stack_kernels as sample


def example():
    with closing(sqlite3.connect(":memory:")) as db:
        sample.fixture(db)
        # Scale the 1,000 ns toy window to a second for readable calculations.
        for table in (
            "NVTX_EVENTS",
            sample.API,
            sample.KERNEL,
            sample.sk.KIND + "MEMCPY",
            sample.sk.KIND + "MEMSET",
        ):
            db.execute(f"UPDATE {table} SET start=start*1000000,end=end*1000000")
        return sample.sk.extract(db, sample.JOB)


class StackKernelReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = example()

    def test_costs(self):
        text = report.render(self.data)
        self.assertEqual(set(report.PHASES), sample.sk.LABELS | {"unassigned"})
        self.assertEqual(set(report.FAMILIES), report.KERNELS | report.TRANSFERS)
        for s in (
            "Job 95001, rank 0",
            "1, 4, 2, 3 and 3 trunk rounds",
            "**Backward · GEMM**",
            "| All | 1,000.0 | 251.0 | 749.0 | 281.0 | 40.0 | 221.0 | 8.6 |",
            "| Backward | 200.0 | 130.0 | 70.0 | 160.0 | 20.0 | 100.0 | 3.0 |",
            "| Backward | GEMM | 2.0 | 45,000.00 | 90.0 | 60.0 | 45.0 |",
            "10 of 20 backward operations",
            "43 kernels and 10 copies or fills",
            "5 fill API calls",
            "30.00 ms per update",
            "would remove 1.7 ms",
        ):
            self.assertIn(s, text)
        self.assertLess(
            text.index("| Backward | GEMM"), text.index("| Backward | Pointwise")
        )
        self.assertNotIn("PRIVATE", text)
        self.assertNotIn(";", text)
        for phase in self.data["phases"].values():
            for item in phase["top"]:
                self.assertNotIn(item["symbol"], text)
        alt = deepcopy(self.data)
        alt["phases"]["backward"]["top"][0]["symbol"] = "0123456789abcdef"
        self.assertEqual(report.render(alt), text)

    def test_reject_inconsistent(self):
        for path, value in (
            (("rank",), 1),
            (("job",), True),
            (("coverage", "runtime"), 1),
            (("steps", 0, "cycles"), 2),
            (("steps", 0, "backward", "kernel_api_ms"), 10),
            (("steps", 1, "totals", "overlap_ms"), 0),
            (("totals", "max_gap_ms"), 1),
            (("totals", "gap_ms"), 0),
            (("totals", "off_thread_calls"), 0),
            (("totals", "work_ms"), float("inf")),
            (("phases", "ema", "host_ms"), float("nan")),
            (("phases", "backward", "solo_ms"), 100),
            (("phases", "loss", "families", "gemm", "calls"), True),
            (("phases", "loss", "families", "gemm", "work_ms"), 0),
            (("phases", "backward", "top", 0, "symbol"), "PRIVATE"),
            (("phases", "backward", "top", 0, "family"), "PRIVATE"),
            (("phases", "backward", "top", 0, "geometry", 0, "grid"), [1, 0, 3]),
            (("phases", "backward", "top", 0, "geometry", 0, "calls"), 100),
            (("phases", "backward", "top", 0, "geometry", 0, "solo_ms"), 0),
            (("phases", "backward", "top", 0, "geometry", 0, "extra"), "PRIVATE"),
            (("phases", "backward", "top"), []),
            (("phases", "PRIVATE"), {}),
        ):
            d = deepcopy(self.data)
            target = d
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.render(d)

    def test_stdin_and_invalid_path(self):
        def run(raw=b"", *args):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    str(Path(report.__file__).resolve()),
                    *args,
                ],
                input=raw,
                capture_output=True,
                check=False,
            )

        payload = json.dumps(self.data).encode()
        result = run(payload)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.decode(), report.render(self.data) + "\n")
        bad = payload.replace(b'"job":', b'"job":"PRIVATE","job":', 1)
        for result in (run(bad), run(b'{"PRIVATE":'), run(b"", "PRIVATE/missing")):
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertEqual(result.stderr, b"Invalid kernel summary\n")


if __name__ == "__main__":
    unittest.main()
