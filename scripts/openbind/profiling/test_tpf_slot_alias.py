"""Recheck the private alias observer, its receipts and the wheel autograd path."""

import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class Alias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.openbind.profiling import tpf_slot_alias

        cls.alias = tpf_slot_alias
        tmp = cls.enterClassContext(TemporaryDirectory())
        cls.folder = cls.alias.stage(Path(tmp) / "trial")

    def test_isolated_sources(self):
        files = self.alias.restore.evidence(self.folder)
        self.assertEqual(files["tpf_slot_vjp.py"], self.alias.STAGED)
        self.assertNotEqual(self.alias.STAGED, self.alias.restore.STAGED)
        self.assertEqual(files["rerun.py"], self.alias.RUNNER)
        reader = self.alias.emit(self.folder)
        compile(reader, "reader", "exec")
        self.assertIn(self.alias.STAGED, reader)
        helper = self.folder / "tpf_slot_vjp.py"
        original = helper.read_bytes()
        try:
            helper.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                self.alias.emit(self.folder)
        finally:
            helper.write_bytes(original)

    def test_proofs(self):
        from scripts.openbind.profiling.test_tpf_slot_restore import sample

        rows = [
            dict(sample(n), storage_rebindings=180, readonly_checks=180)
            for n in [1, 3, 1, 2, 1] * 8
        ]
        report = self.alias.collect(self.folder, rows, 9800)
        self.assertEqual(report["alias_sha256"], self.alias.STAGED)
        self.assertEqual(report["per_rank_update"], rows)
        for key, count in {
            "storage_rebindings": 7200,
            "readonly_checks": 7200,
            "restore_tensors": 7200,
            "input_content_checks": 12000,
            "verified_outputs": 2400,
            "verified_lse": 2400,
            "verified_shadow": 2400,
            "delta_pairs": 2400,
            "vjp_tensors": 9600,
        }.items():
            self.assertEqual(report["totals"][key], count)
        for bad in (
            sample(1),
            dict(rows[0], storage_rebindings=179),
            dict(rows[0], storage_rebindings=180.0),
            dict(rows[0], readonly_checks=179),
            dict(rows[0], verified_shadow=59),
            dict(rows[0], verified_bias=59),
            dict(rows[0], vjp_tensors=239),
            dict(rows[0], min_vjp_free_bytes=8 * 2**30 - 1),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                self.alias.collect(self.folder, [bad, *rows[1:]], 9800)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("turbopairformer"),
        "CPU torch and wheel required",
    )
    def test_wheel(self):
        for name in (
            "test_tpf_slot_observer.py",
            "test_tpf_slot_vjp.py",
            "test_tpf_slot_timing.py",
            "test_tpf_slot_alias.py",
        ):
            shutil.copyfile(self.alias.rerun.HERE / name, self.folder / name)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_tpf_slot_alias import wheel\n"
                "wheel()",
            ],
            cwd=self.folder.parents[2],
            text=True,
            capture_output=True,
            timeout=80,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("skipped=", proc.stderr)


def wheel():
    """Run the original four checks and alias-specific tests in the 60-site tree."""
    import torch

    from scripts.openbind.profiling import test_tpf_slot_vjp as fixture
    from scripts.openbind.profiling import tpf_slot_vjp as probe
    from scripts.openbind.profiling.test_tpf_slot_timing import TimingReplay

    class AliasReplay(fixture.WheelReplay):
        loss = TimingReplay.loss

        def restored(self, tracker):
            super().restored(tracker)
            self.assertFalse(tracker.sources or tracker.bindings)

        def test_readonly_storage_and_fresh_updates(self):
            # Keep the old storages live so the allocator cannot reuse pointers.
            previous = []
            for _ in range(2):
                self.x = torch.randn_like(self.x, requires_grad=True)
                expected = torch.autograd.grad(self.loss(), self.x)[0]
                self.deltas.clear()
                self.gradients.clear()
                self.fresh.clear()
                tracker = self.attach()
                loss = self.loss()
                stored = [row[0] for row in tracker.saved.values()]
                snapshot = [
                    (probe.signature(*row), [x.clone() for x in row]) for row in stored
                ]
                self.assertEqual(len(stored), 60)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    actual = pool.submit(torch.autograd.grad, loss, self.x).result(
                        timeout=10
                    )[0]
                self.assertNotEqual(tracker.owner, tracker.worker)
                self.assertTrue(torch.equal(actual, expected))
                proof = tracker.close()
                self.restored(tracker)
                self.assertEqual(proof["storage_rebindings"], 180)
                self.assertEqual(proof["readonly_checks"], 180)
                pointers = {tuple(x.data_ptr() for x in row) for row in stored}
                live = {
                    (delta[1], gradient[1], delta[2])
                    for delta, gradient in zip(
                        self.deltas[::2], self.gradients[::2], strict=True
                    )
                }
                self.assertEqual(live, pointers)
                self.assertEqual(len(live), 60)
                old = {x.data_ptr() for row in previous for x in row}
                fresh = {ptr for row in self.fresh for ptr in row}
                self.assertFalse((old | fresh) & {ptr for row in live for ptr in row})
                for row, (signature, copies) in zip(stored, snapshot, strict=True):
                    self.assertEqual(probe.signature(*row), signature)
                    for a, b in zip(row, copies, strict=True):
                        self.assertTrue(
                            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                        )
                previous = stored

        def test_bad_context_source_or_reuse(self):
            for fault in ("version", "pointer", "stride", "worker", "stream", "reuse"):
                with self.subTest(fault=fault):
                    tracker = self.attach()
                    loss = self.loss()
                    src = next(iter(tracker.saved.values()))[0][0]
                    if fault == "version":
                        src.add_(0)
                    elif fault == "pointer":
                        src.data = src.clone()
                    elif fault == "stride":
                        src.data = src.transpose(1, 2)
                    elif fault == "worker":
                        tracker.worker = -1
                    elif fault == "stream":
                        tracker.stream = object()
                    else:
                        torch.autograd.grad(loss, self.x, retain_graph=True)
                    with self.assertRaises(ValueError):
                        torch.autograd.grad(loss, self.x)
                    tracker.remove()
                    self.restored(tracker)

        def inject(self, fault, label):
            def mutate(q, k, v, dy, lse, delta, mask, bias):
                answer = self.backward(q, k, v, dy, lse, delta, mask, bias)
                item = tracker.bindings.get(lse.data_ptr())
                if item is not None:
                    if fault == "source":
                        item[1][0].add_(0)
                    elif fault == "alias":
                        item[3][0].add_(0)
                    else:
                        lse.data.add_(1)  # Simulate a raw kernel write.
                return answer

            with patch.object(self.sr, fixture.SR, mutate):
                tracker = self.attach()
                with self.assertRaisesRegex(ValueError, label):
                    self.step(0)
                tracker.remove()
            self.restored(tracker)

        def test_writes_through_independent_versions(self):
            for fault, label in (
                ("source", "alias mutation"),
                ("alias", "alias mutation"),
                ("raw", "read-only alias bytes"),
            ):
                with self.subTest(fault=fault):
                    self.inject(fault, label)

    result = unittest.TextTestRunner().run(
        unittest.defaultTestLoader.loadTestsFromTestCase(AliasReplay)
    )
    if not result.wasSuccessful() or result.testsRun != 7 or result.skipped:
        raise SystemExit(1)
