"""Exercise the indexed, fused optimizer probe against a complete local prefix."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_smoke as run
from scripts.openbind.profiling import test_index_adds_smoke as prior
from scripts.openbind.profiling import test_index_optimizer_receipts as fixture
from scripts.openbind.profiling.test_graph_depth import replaced, write


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the archived indexed input and additions fixtures, extending
        # the synthetic backward receipts before the first prefix check.
        optim = fixture.OptimizerReceipts()
        cls.addClassCleanup(optim.doCleanups)
        optim.setUp()
        cls.summary = optim.summary
        cls.optim = optim.root
        with patch.object(prior, "run", run):
            prior.Rehearsal.setUpClass.__func__(cls)

    @classmethod
    def prefix(cls):
        case = cls.case
        if cls.staged.CLIP_CALL not in case.calls:
            case.calls[cls.staged.CLIP_CALL] = 1
            write(case.run_dir / "dispatch.json", case.calls)
            for rank in range(8):
                key = f"rank-{rank}/update-checks.json"
                path = case.attempt / key
                rows = json.loads(path.read_text())
                checks = json.loads((cls.optim / key).read_text())
                for row, opt in zip(rows, checks, strict=True):
                    row.update(opt)
                write(path, rows)
        return prior.Rehearsal.prefix.__func__(cls)

    def reader(self):
        with patch.object(prior, "run", run):
            return prior.Rehearsal.reader(self)

    def test_rehearsal(self):
        run.prior()
        self.assertIn("00:15:00", (self.case.root / "submission/commands").read_text())
        self.assertEqual(self.case.plan["manifests"]["candidate/core"], run.CORE)
        self.assertEqual(self.case.plan["manifests"]["candidate/helpers"], run.HELPERS)
        self.assertNotIn("receiver_loop", self.case.plan)
        for check in (
            self.staged.validate_stack_loop,
            self.staged.validate_stack_index,
            self.staged.validate_adds,
        ):
            check(self.case.plan)
            for field in (
                "stop",
                "stack_loop",
                "stack_index_check",
                "adds_fast_sha256",
                "patch_sha256",
                "expected_calls",
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check(self.case.plan | {field: None})

    def test_reader(self):
        result = self.reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["optimizer"], self.summary)
        self.assertEqual(data["additions"]["exact_tensors"], 1680)
        self.assertEqual(data["native_gradient_checks"], 6240)
        with self.assertRaises(ValueError):
            run.validate(data, 100)
        data["job"] = 10090
        self.assertIs(run.validate(data, 10090), data)
        for field in ("optimizer", "additions", "index"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                run.validate(data | {field: {}}, 10090)

    def test_reject_incomplete_receipts(self):
        last = self.case.attempt / "rank-7"
        for path, before, after in (
            (last / "update-checks.json", '"reset": 1', '"reset": 0'),
            (last / "fused-counts.json", '"fused": 48', '"fused": 47'),
            (last / "index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            (self.case.run_dir / "dispatch.json", self.staged.CLIP_CALL, "wrong"),
        ):
            with self.subTest(name=path.name), replaced(path, before, after):
                self.assertNotEqual(self.prefix().returncode, 0)
                self.assertNotEqual(self.reader().returncode, 0)
