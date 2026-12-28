"""Assemble a 44-update indexed timing prefix, including both phase clocks."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import sampler_clock as run
from scripts.openbind.profiling import sampler_counts as counts
from scripts.openbind.profiling import test_index_adds_clock as base
from scripts.openbind.profiling.test_graph_depth import replaced


def proof(step):
    return dict(
        atoms=2560,
        transfer="verified",
        mask="omitted",
        schedule={"staged": 1, "hits" if step > 201 else "builds": 1},
        gather=dict(indexed=1, fallbacks=0),
        atom_hits=19,
        encoder_hits=19,
        decoder_hits=19,
        payload_bytes=64225280,
    )


class SamplerClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(base.IndexedAddsClock):
            pass

        def write(path, data):
            base_write(path, data)
            if path.name == "fused-counts.json":
                candidate = SimpleNamespace(rows=[proof(i) for i in range(201, 245)])
                counts.commit(candidate, data[0]["rank"], path.parent)

        base_write = base.write
        cls.addClassCleanup(Fixture.doClassCleanups)
        with patch.object(base, "probe", run), patch.object(base, "write", write):
            Fixture.setUpClass()
        cls.fixture = Fixture()
        cls.case = Fixture.case

    def test_rehearsal(self):
        dry = run.rehearsal(self.fixture.tools, "worker-7")
        self.assertIn("Local rehearsal only", dry)
        self.assertIn("candidate candidate-phases 100", dry)
        self.assertIn("00:25:00", (self.case.root / "submission/commands").read_text())
        self.assertIn(run.HELPERS, dry)

    def test_unbound_proof_cannot_launch(self):
        for action in ("--check", "--submit"):
            with (
                patch.object(run, "PROOF", ""),
                patch.object(run.base.training, "evidence"),
                patch.object(sys, "argv", ["probe", action, "worker-7"]),
                patch.object(run, "stage") as stage,
                self.assertRaises(ValueError),
            ):
                run.main()
            stage.assert_not_called()

    def test_reader(self):
        result = self.fixture.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        data = json.loads(result.stdout)
        run.validate(data, 100, fixture=True)
        self.assertEqual(data["compiled_calls"], 11264)
        self.assertEqual(data["fused_calls"], 16896)
        self.assertEqual(data["verified_draws"], 352)
        self.assertEqual(len(data["entry"][7]), 24)
        coverage = counts.validate(data["sampler"])
        self.assertEqual(coverage["max_bytes"], 64225280)
        self.assertEqual(coverage["indexed"], 352)
        self.assertEqual(coverage["atom_hits"], 6688)
        self.assertEqual(coverage["builds"], 8)
        self.assertEqual(coverage["hits"], 344)
        self.assertEqual(coverage["encoder_hits"], coverage["decoder_hits"])
        with self.assertRaises(ValueError):
            run.validate(data, 100)
        data["entry"][7][-1][0] += 1
        with self.assertRaises(ValueError):
            run.validate(data, 100, fixture=True)

    def test_counter_errors(self):
        f = self.case
        prefix = f.attempt / "prefix.json"
        saved = prefix.read_bytes()
        path = f.attempt / "rank-7/sampler-counts.json"
        for before, after in (
            ('"rank": 7', '"rank": 6'),
            ('"decoder_hits": 19', '"decoder_hits": 18'),
            ('"indexed": 1', '"indexed": true'),
            ('"step": 244', '"step": 243'),
            ('"atoms": 2560', '"atoms": 2559'),
            ('"mask": "omitted"', '"mask": "absent", "mask": "omitted"'),
        ):
            with self.subTest(after=after), replaced(path, before, after):
                try:
                    self.assertNotEqual(self.fixture.read().returncode, 0)
                    self.assertNotEqual(f.shell(f.prefix).returncode, 0)
                finally:
                    prefix.write_bytes(saved)

    def test_fallback_coverage(self):
        rows = [counts.row(1, i, proof(i)) for i in range(201, 245)]
        rows[20]["proof"].update(
            transfer="stale",
            mask="unverified",
            atom_hits=0,
            encoder_hits=0,
            decoder_hits=0,
            payload_bytes=0,
            gather={"indexed": 0, "fallbacks": 20},
        )
        c = counts.verify(rows, 1)
        self.assertEqual(
            (c["transfer_stale"], c["fallbacks"], c["indexed"]), (1, 20, 43)
        )
        rows[20]["proof"]["atom_hits"] = 19
        with self.assertRaises(ValueError):
            counts.verify(rows, 1)
