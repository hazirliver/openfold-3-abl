"""Validate generated timing hooks, receipts and rank joins at 60 slots."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_skip as probe
from scripts.openbind.profiling.test_slot_collectives import example

READER = """
from pathlib import Path
import json
from unittest.mock import patch
from scripts.openbind.profiling import rerun, suite
p=json.load(open("keys"))
with patch.object(rerun, "validate_phase_probe"):
    print(json.dumps(suite.slot_window_proofs(p, Path("observed"), Path("run"))))
"""


def record(rank, step):
    n = step % 2 + 1
    row = dict(
        version=1,
        crop=768,
        slots=60,
        first_block=18,
        recycles=n,
        no_grad=n * 60,
        forward=60,
        restored=60,
        copy_count=180,
        native=(n + 1) * 60,
        released=60,
        retained_bytes=60 * 297 * 2**20,
        early_stops=0,
        memory_samples=3,
        alloc_retries=0,
        ooms=0,
        total_bytes=79 * 2**30,
        min_free_bytes=16 * 2**30,
        peak_allocated_bytes=60 * 2**30,
        peak_reserved_bytes=61 * 2**30,
    )
    metrics = dict(
        event="update",
        rank=rank,
        step=step,
        microbatches=[dict(recycles=n)],
        peak_allocated_bytes=60 * 2**30,
        peak_reserved_bytes=61 * 2**30,
    )
    return dict(rank=rank, step=step, proof=row, collectives=example()), metrics


class Skip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.folder = probe.stage(Path(tmp) / "trial")
        cls.root = cls.folder.parents[2]

    def test_source(self):
        compile(probe.emit(self.folder), "reader", "exec")
        self.assertTrue((self.folder / probe.MODULE).is_file())
        with (
            patch.object(probe, "TIMING", "0" * 64),
            self.assertRaises(ValueError),
        ):
            probe.stage(self.root.parent / "bad")

    def test_rank_proof(self):
        base = self.root / "observed"
        metrics = self.root / "run/metrics"
        metrics.mkdir(parents=True)
        (self.root / "keys").write_text(
            json.dumps(
                dict(
                    slot_window_sha256=probe.tpf_slot60.OBSERVER,
                    slot_timing_sha256=probe.TIMING,
                    slot_collectives_sha256=probe.rerun.SLOT_COLLECTIVES,
                )
            )
        )
        for rank in range(8):
            folder = base / f"rank-{rank}"
            folder.mkdir(parents=True)
            calls, events = zip(
                *(record(rank, i) for i in range(201, 245)), strict=True
            )
            path = folder / "slot-window-checks.json"
            path.write_text(json.dumps(calls))
            (metrics / f"rank-{rank:05d}.jsonl.partial").write_text(
                "".join(json.dumps(x) + "\n" for x in events)
            )

        def read():
            return json.loads(
                subprocess.check_output(
                    [sys.executable, "-BS", "-c", READER],
                    cwd=self.root,
                    stderr=subprocess.PIPE,
                )
            )

        rows = read()
        proof = probe.cost.read(probe.cost.ROOT, probe.cost.DEEP_WINDOW)
        # The old exporter attached the observer hashes at top level. This
        # export puts all source hashes alongside the unmodified phase proof.
        proof.pop("slot_observer_sha256")
        proof.pop("slot_collectives_sha256")
        proof.update(job=9800, slot_memory=rows)
        data = dict(sources=probe.pins(self.folder), proof=proof)
        self.assertEqual(probe.validate(self.folder, data, 9800), data)
        self.assertEqual(sum(x["restored"] for x in rows), 21120)
        for row in (
            dict(min_free_bytes=10.0 * 2**30),
            dict(min_flat_free_bytes=100 * 2**30),
            dict(peak_reserved_bytes=74 * 2**30),
            dict(peak_allocated_bytes=True),
            dict(extra=0),
        ):
            with patch.dict(rows[0], row), self.assertRaises(ValueError):
                probe.validate(self.folder, data, 9800)
        with (
            patch.dict(rows[7], native=6599),
            self.assertRaises(ValueError),
        ):
            probe.validate(self.folder, data, 9800)
        calls[43]["proof"]["restored"] -= 1
        path.write_text(json.dumps(calls))
        with self.assertRaises(subprocess.CalledProcessError):
            read()

    @unittest.skipUnless(
        find_spec("torch") and find_spec("turbopairformer"), "CPU wheel required"
    )
    def test_generated_wheel(self):
        for name in (
            "test_tpf_slot_observer.py",
            "test_tpf_slot_vjp.py",
            "test_tpf_slot_timing.py",
        ):
            shutil.copyfile(probe.rerun.HERE / name, self.folder / name)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "scripts.openbind.profiling.test_tpf_slot_timing",
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=80,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("skipped=", proc.stderr)
        self.assertIn("Ran 7 tests", proc.stderr)
