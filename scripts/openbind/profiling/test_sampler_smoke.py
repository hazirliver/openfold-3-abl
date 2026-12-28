"""Exercise the staged prefix and reader on archived and synthetic evidence."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.openbind.profiling import sampler_smoke as run
from scripts.openbind.profiling import test_index_adds_smoke as base
from scripts.openbind.profiling.test_graph_depth import replaced, write


def row(rank, step):
    return dict(
        rank=rank,
        step=step,
        cuda=True,
        crop=768,
        atoms=2560,
        mask="omitted",
        transfer="verified",
        schedule={"staged": 1, "builds" if step == 201 else "hits": 1},
        gather=dict(checked=20, fallbacks=0),
        reuse=dict(
            atom_hits=19,
            atom_checks=57,
            encoder_hits=19,
            decoder_hits=19,
            norm_checks=38,
            atom_bytes=22282240,
            norm_bytes=41943040,
        ),
        stock=dict(exact=False, relative=0.0001),
        candidate=dict(exact=True, relative=0.0),
    )


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(base.Rehearsal):
            @classmethod
            def prefix(cls):
                for rank in range(8):
                    write(
                        cls.case.attempt / f"rank-{rank}/sampler-checks.json",
                        [row(rank, step) for step in range(201, 206)],
                    )
                return super().prefix()

        cls.addClassCleanup(Fixture.doClassCleanups)
        with patch.object(base, "run", run):
            Fixture.setUpClass()
        cls.fixture = Fixture()
        cls.case = Fixture.case

    def reader(self):
        with patch.object(base, "run", run):
            return self.fixture.reader()

    def test_unchanged_workload(self):
        run.prior()
        output = io.StringIO()
        with redirect_stdout(output):
            run.launch(self.fixture.folder, "worker-6")
        self.assertIn("Local rehearsal only", output.getvalue())
        self.assertIn("00:15:00", (self.case.root / "submission/commands").read_text())
        self.assertEqual(self.case.plan["manifests"]["candidate/helpers"], run.HELPERS)
        self.assertEqual(
            self.case.plan["manifests"]["candidate/core"], run.base.live.CORE
        )
        for name in run.PINS:
            key = name + "_sha256"
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.fixture.staged.validate_stack_index(self.case.plan | {key: None})

    def test_joined_receipt(self):
        result = self.reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        data = json.loads(result.stdout)
        with self.assertRaises(ValueError):
            run.validate(data, 100)
        data["job"] = 10014
        run.validate(data, 10014)
        self.assertEqual(data["native_gradient_checks"], 6240)
        self.assertEqual(data["additions"]["fused"], 1920)
        self.assertEqual(data["sampler"][7][4], row(7, 205))
        full = run.coverage(data, 10014)
        self.assertTrue(full["complete_coverage"])
        self.assertEqual(full["transfers"], {"verified": 40})
        self.assertEqual(full["checked"], 800)
        self.assertEqual(full["schedule_hits"], 32)
        self.assertEqual(full["atom_checks"], 2280)
        self.assertEqual(full["norm_checks"], 1520)
        self.assertEqual(full["max_cache_bytes"], 64225280)
        self.assertEqual(full["errors"]["stock"]["exact"], 0)
        self.assertEqual(full["errors"]["candidate"]["exact"], 40)
        proof = data["sampler"][7][4]
        for change in (
            dict(rank=6),
            dict(step=206),
            dict(mask=""),
            dict(cuda=1),
            dict(crop=384),
            dict(gather=dict(checked=19, fallbacks=0)),
            dict(schedule=dict(hits=1, staged=True)),
            dict(candidate=dict(exact=True, relative=0.0001)),
            dict(stock=dict(exact=False, relative=0.011)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data["sampler"][7][4] = proof | change
                run.validate(data, 10014)
        # Documented fallbacks are valid observations, never successful gathers.
        data["sampler"][7][4] = proof | dict(
            transfer="unverified",
            mask="unverified",
            gather=dict(checked=0, fallbacks=20),
        )
        partial = run.coverage(data, 10014)
        self.assertFalse(partial["complete_coverage"])
        self.assertEqual(partial["fallbacks"], 20)

    def test_corrupted_evidence(self):
        folder = self.case.attempt / "rank-7"
        for name, before, after in (
            ("sampler-checks.json", '"checked": 20', '"checked": 19'),
            ("sampler-checks.json", '"atom_checks": 57', '"atom_checks": 56'),
            ("sampler-checks.json", '"norm_bytes": 41943040', '"norm_bytes": 0'),
            ("sampler-checks.json", '"cuda": true', '"cuda": false, "cuda": true'),
            ("sampler-checks.json", '"builds": 1', '"hits": 1'),
            ("fused-counts.json", '"fused": 48', '"fused": 47'),
            ("index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            ("update-checks.json", '"step": 201', '"step": 200'),
        ):
            with self.subTest(name=name), replaced(folder / name, before, after):
                result = base.Rehearsal.prefix.__func__(type(self.fixture))
                self.assertNotEqual(result.returncode, 0)
                self.assertNotEqual(self.reader().returncode, 0)
