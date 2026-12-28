"""Exercise disposable 60-site storage reuse and the 44-update rank joins."""

import json
import shutil
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.openbind.profiling import tpf_slot_share_timing

        cls.probe = tpf_slot_share_timing
        tmp = cls.enterClassContext(TemporaryDirectory())
        cls.folder = cls.probe.stage(Path(tmp) / "trial")
        cls.root = cls.folder.parents[2]

    def test_sources(self):
        probe = self.probe
        self.assertEqual(probe.pins(self.folder), probe.PINS)
        self.assertNotEqual(probe.TIMING, probe.skip.TIMING)
        text = (self.folder / probe.skip.MODULE).read_text()
        self.assertEqual(text.count("dst.set_(src)"), 1)
        for word in (
            "copy_(",
            "synchronize(",
            "torch.equal(",
            ".clone(",
            "tpf_slot_vjp",
        ):
            self.assertNotIn(word, text)
        reader = probe.emit(self.folder)
        compile(reader, "reader", "exec")
        self.assertIn(probe.TIMING, reader)
        self.assertNotIn(probe.skip.TIMING, reader)
        for name in probe.PINS:
            path = self.folder / name
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n")
                with self.assertRaises(ValueError):
                    probe.emit(self.folder)
            finally:
                path.write_bytes(original)

    def test_prior(self):
        from scripts.openbind.profiling.test_tpf_slot_restore import sample

        probe = self.probe
        root = Path(self.enterContext(TemporaryDirectory()))
        skip = probe.skip
        for name in (
            probe.MICRO,
            skip.TRIAL,
            skip.cost.DEEP_WINDOW + ".json",
            skip.cost.DEEP_INPUTS + ".json",
        ):
            shutil.copyfile(skip.cost.ROOT / name, root / name)
        rows = [
            dict(sample(n), storage_rebindings=180, readonly_checks=180)
            for n in [1, 3, 1, 2, 1] * 8
        ]
        live = probe.alias.collect(probe.alias.stage(root / "alias"), rows, 9675)
        path = root / probe.ALIAS
        path.write_text(json.dumps(live))
        with patch.object(probe, "ALIAS_SHA256", None), self.assertRaises(ValueError):
            probe.prior(root)
        with patch.object(probe, "ALIAS_SHA256", probe.rerun.sha(path)):
            probe.prior(root)
            with (
                patch.object(probe, "MICRO_SHA256", "0" * 64),
                self.assertRaises(ValueError),
            ):
                probe.prior(root)
            path.write_text(json.dumps(live | dict(job=9676)))
            with self.assertRaises(ValueError):
                probe.prior(root)
        # A receipt with a valid digest still has to reconstruct the same live run.
        with (
            patch.object(probe, "ALIAS_SHA256", probe.rerun.sha(path)),
            patch.object(skip, "prior"),
            self.assertRaises(ValueError),
        ):
            probe.prior(root)
        trial = json.loads((root / probe.MICRO).read_bytes())
        trial["timings"]["screen_passed"] = False
        with (
            patch.object(probe, "_read", side_effect=[trial, live]),
            patch.object(skip, "prior"),
            patch.object(probe.micro, "stage"),
            patch.object(probe.micro, "validate"),
            patch.object(probe.alias, "stage") as stage,
            self.assertRaises(ValueError),
        ):
            probe.prior(root)
        stage.assert_not_called()

    def test_action_guard(self):
        probe = self.probe
        with (
            patch.object(probe, "prior") as gate,
            patch.object(subprocess, "run") as run,
        ):
            for action in ("check", "submit"):
                gate.side_effect = ValueError()
                with self.assertRaises(ValueError):
                    probe.run(self.folder, "worker-8", action)
                run.assert_not_called()
                gate.side_effect = None
                probe.run(self.folder, "worker-8", action)
                command = run.call_args.args[0]
                self.assertEqual(command[-3:], ["--node", "worker-8", "--" + action])
                self.assertIn("--slot-window", command)
                self.assertEqual(run.call_args.kwargs, dict(cwd=self.root, check=True))
                run.reset_mock()
            with self.assertRaises(ValueError):
                probe.run(self.folder, "worker-1,worker-2", "submit")
            run.assert_not_called()
            probe.run(self.folder, "worker-8", "dry")
            self.assertEqual(gate.call_count, 4)
            self.assertEqual(run.call_args.args[0][-1], "worker-8")

    def test_rank_proofs(self):
        from scripts.openbind.profiling import test_tpf_slot_skip as fixture

        probe = self.probe
        (self.root / "keys").write_text(
            json.dumps(
                dict(
                    slot_timing_sha256=probe.TIMING,
                    slot_window_sha256=probe.tpf_slot60.OBSERVER,
                    slot_collectives_sha256=probe.rerun.SLOT_COLLECTIVES,
                )
            )
        )
        metrics = self.root / "run/metrics"
        metrics.mkdir(parents=True)
        for rank in range(8):
            folder = self.root / f"observed/rank-{rank}"
            folder.mkdir(parents=True)
            rows, events = zip(
                *(fixture.record(rank, step) for step in range(201, 245)), strict=True
            )
            for r in rows:
                r["proof"].update(copy_count=0, storage_rebindings=180)
            path = folder / "slot-window-checks.json"
            path.write_text(json.dumps(rows))
            (metrics / f"rank-{rank:05d}.jsonl.partial").write_text(
                "".join(json.dumps(row) + "\n" for row in events)
            )

        def read():
            return json.loads(
                subprocess.check_output(
                    [sys.executable, "-BS", "-c", fixture.READER],
                    cwd=self.root,
                    stderr=subprocess.PIPE,
                )
            )

        ranks = read()
        self.assertEqual(sum(x["storage_rebindings"] for x in ranks), 63360)
        self.assertEqual(sum(x["copies"] for x in ranks), 0)
        self.assertEqual(sum(x["restored"] for x in ranks), 21120)
        proof = probe.skip.cost.read(probe.skip.cost.ROOT, probe.skip.cost.DEEP_WINDOW)
        proof.pop("slot_observer_sha256")
        proof.pop("slot_collectives_sha256")
        proof.update(job=9800, slot_memory=ranks)
        data = dict(sources=probe.pins(self.folder), proof=proof)
        self.assertIs(probe.collect(self.folder, data, 9800), data)
        for job in (False, 9675, 9800.0, 9801):
            with self.assertRaises(ValueError):
                probe.collect(self.folder, data, job)
        for target, field, bad in (
            (data["sources"], "tpf_slot_timing.py", probe.skip.TIMING),
            (proof, "compiled_calls", 11263),
            (proof, "receiver", {}),
            (proof, "slot_memory", ranks[::-1]),
            (ranks[0], "storage_rebindings", 7919),
            (ranks[0], "storage_rebindings", 7920.0),
            (ranks[0], "copies", False),
            (ranks[0], "copies", 7920),
            (ranks[0], "min_flat_free_bytes", 8 * 2**30 - 1),
            (ranks[0], "peak_reserved_bytes", 74 * 2**30),
            (ranks[0], "ooms", 1),
            (ranks[0], "native", 6599),
            (ranks[0], "extra", 0),
        ):
            with patch.dict(target, {field: bad}), self.assertRaises(ValueError):
                probe.collect(self.folder, data, 9800)
        for target, bad in (
            (rows[0], dict(step=202)),
            (rows[0]["proof"], dict(storage_rebindings=179)),
            (rows[-1]["proof"], dict(storage_rebindings=180.0)),
            (rows[-1]["proof"], dict(copy_count=1)),
            (rows[-1]["proof"], dict(peak_reserved_bytes=62 * 2**30)),
            (rows[-1]["collectives"], dict(alloc_retries=1)),
        ):
            with (
                patch.dict(target, bad),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                path.write_text(json.dumps(rows))
                read()

    @unittest.skipUnless(
        find_spec("torch") and find_spec("turbopairformer"),
        "CPU torch and wheel required",
    )
    def test_wheel(self):
        for name in (
            "test_tpf_slot_observer.py",
            "test_tpf_slot_vjp.py",
            "test_tpf_slot_timing.py",
            "test_tpf_slot_share_timing.py",
        ):
            shutil.copyfile(self.probe.rerun.HERE / name, self.folder / name)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_tpf_slot_share_timing "
                "import wheel\nwheel()",
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=80,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


def wheel():
    """Use the installed autograd adapter with CPU kernels in the staged tree."""
    import torch

    from scripts.openbind.profiling import tpf_slot_timing as timing
    from scripts.openbind.profiling.test_tpf_slot_timing import TimingReplay

    class Shared(TimingReplay):
        def test_repeated_updates(self):
            variants = ((1, True), (3, False), (0, True))
            samples = [torch.randn_like(self.x, requires_grad=True) for _ in variants]
            with torch.random.fork_rng(devices=[]):
                expected = []
                for self.x, (cycles, stop) in zip(samples, variants, strict=True):
                    expected.append(self.trial(cycles, stop))
            tracker = self.attach()
            for i, (cycles, stop) in enumerate(variants):
                self.x = samples[i]
                tracker.start_step(201 + i)
                actual = self.trial(cycles, stop)
                receipt = tracker.finish_step(201 + i)
                self.assertEqual(receipt["storage_rebindings"], 180)
                self.assertEqual(receipt["copy_count"], 0)
                self.assertEqual(receipt["released"], 60)
                self.assertEqual(self.calls, [False] * ((cycles + 1) * 60))
                self.assertFalse(tracker.saved)
                for a, b in zip(actual, expected[i], strict=True):
                    self.assertTrue(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    )
            self.check_removed(tracker)

        def test_actual_storage_and_versions(self):
            tracker = self.attach()
            tracker.start_step(201)
            loss = self.loss()
            stored = [row[0] for row in tracker.saved.values()]
            signatures = [timing.signature(*row) for row in stored]
            copies = [[x.clone() for x in row] for row in stored]
            torch.autograd.grad(loss, self.x)
            live = {
                (delta[1], gradient[1], delta[2])
                for delta, gradient in zip(self.deltas, self.gradients, strict=True)
            }
            self.assertEqual(len(live), 60)
            self.assertEqual(live, {tuple(x.data_ptr() for x in row) for row in stored})
            self.assertEqual(tracker.finish_step(201)["storage_rebindings"], 180)
            self.assertEqual(signatures, [timing.signature(*row) for row in stored])
            for row, original in zip(stored, copies, strict=True):
                for a, b in zip(row, original, strict=True):
                    self.assertTrue(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    )
            self.check_removed(tracker)

        def test_stale_and_changed_layout(self):
            for fault in ("pointer", "layout"):
                tracker = self.attach()
                tracker.start_step(201)
                loss = self.loss()
                src = tracker.saved[58][0][0]
                src.data = src.clone() if fault == "pointer" else src.transpose(1, 2)
                with self.assertRaisesRegex(ValueError, "mutated slot"):
                    torch.autograd.grad(loss, self.x)
                self.check_removed(tracker)

        def test_failed_rebinding(self):
            tracker = self.attach()
            tracker.start_step(201)
            src = torch.ones(4)
            for dst in (torch.empty(4).view(4), torch.zeros(4).add_(0), torch.empty(5)):
                with self.assertRaisesRegex(ValueError, "alias layout"):
                    tracker._rebind(dst, src)
            with (
                patch.object(torch.Tensor, "set_", torch.Tensor.copy_),
                self.assertRaisesRegex(ValueError, "storage rebind"),
            ):
                tracker._rebind(torch.empty(4), src)
            self.assertEqual(tracker.rebindings, 0)
            self.check_removed(tracker)

    result = unittest.TextTestRunner().run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Shared)
    )
    if not result.wasSuccessful() or result.testsRun != 10 or result.skipped:
        raise SystemExit(1)
