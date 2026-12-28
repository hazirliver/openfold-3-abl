"""Check the immutable trace extension without GPUs or cluster access."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import head_grad_accum as reader
from scripts.openbind.profiling import test_head_grad_trace as prior

OTHER = prior.head.chains.KEYS["C"]


def fixture():
    slots = [OTHER] * 32
    slots[1:4] = [prior.COPY] * 3
    for i in (5, 7, 10, 12, 15, 17, 20, 22, 31, 32):
        slots[i - 1] = prior.GEMM
    for i in (8, 13, 18, 24, 29):
        slots[i - 1] = reader.ADD
    sample = []
    for s in reader.sp.sk.STEPS:
        sequence = (reader.ADD,) + (prior.SEQ + tuple(slots)) * 2
        sample.extend(prior.stream(sequence, step=s, start=s * 100000))
    proof = prior.head.contexts(sample)
    data = reader.neighborhoods(sample, reader.sp.fingerprint(proof))
    add = dict(
        pairs=[
            dict(
                before=reader.sp.signature(prior.GEMM),
                after=reader.sp.signature(OTHER),
                calls=30,
                work_ms=5
                * sum(10 + i + shift for i in (8, 13, 18) for shift in (0, 41))
                / 1e6,
            )
        ],
        step_calls=[11] * 5,
        step_ms=[
            sum(
                end - start
                for _, start, end, part, key in sample
                if part[2] == s and key == reader.ADD
            )
            / 1e6
            for s in reader.sp.sk.STEPS
        ],
    )
    return data, proof, add


class Neighborhoods(unittest.TestCase):
    def test_disjoint_windows_and_total(self):
        data, proof, add = fixture()
        stats = reader.validate(data, proof, add)
        self.assertEqual(len(data["regions"]), 5)
        self.assertEqual(stats[233]["sites"], 2)
        self.assertEqual(stats[233]["near"], 10)
        self.assertEqual(stats[233]["paired"], 6)
        self.assertEqual(stats[233]["first_ns"], 18 + 59)
        self.assertEqual(stats[233]["preceding_ns"], 17 + 22 + 27 + 58 + 63 + 68)
        self.assertEqual(stats[233]["paired_ns"], stats[233]["preceding_ns"] + 6)
        self.assertIn("Other nearby adds", reader.report(stats))
        self.assertEqual(stats[233]["near_ns"] + 1, data["add_ns"][0])
        self.assertEqual(stats[233]["copies_ns"], proof["by_step"][0]["triple_ns"])

    def test_clipping_and_boundaries(self):
        for kwargs in (dict(sid=2), dict(phase="aux_heads"), dict(step=234)):
            sample = [
                *prior.stream(prior.SEQ),
                *prior.stream((reader.ADD,), start=1200, **kwargs),
            ]
            pin = reader.sp.fingerprint(reader.contexts(sample))
            row = reader.neighborhoods(sample, pin)
            self.assertEqual(row["regions"][0]["launches"], [])
        seq = prior.SEQ + (OTHER,) + prior.SEQ + (reader.ADD,) * 33
        sample = list(prior.stream(seq))
        pin = reader.sp.fingerprint(reader.contexts(sample))
        row = reader.neighborhoods(sample, pin)
        self.assertEqual(sorted(len(r["launches"]) for r in row["regions"]), [1, 32])
        self.assertEqual(row["add_calls"][0], 33)
        with self.assertRaises(ValueError):
            reader.neighborhoods(sample, "0" * 64)

    def test_reconcile(self):
        data, proof, add = fixture()
        for change in (
            lambda d: d.update(trace_sha256=""),
            lambda d: d["regions"].pop(),
            lambda d: d["regions"][0].update(sites=True),
            lambda d: d["regions"][0]["launches"].pop(),
            lambda d: d["regions"][0]["launches"][1].__setitem__(3, 99),
            lambda d: d["regions"][0]["launches"][2].__setitem__(1, "unknown"),
            lambda d: d["regions"][0]["launches"][4].__setitem__(1, "1" * 16),
            lambda d: d["regions"][0]["launches"][7].__setitem__(3, 562),
            lambda d: d["regions"][0]["launches"][8].__setitem__(1, "1" * 16),
            lambda d: d["add_calls"].__setitem__(0, 9),
            lambda d: d["add_ns"].__setitem__(1, 1),
        ):
            copy = deepcopy(data)
            change(copy)
            with self.assertRaises(ValueError):
                reader.validate(copy, proof, add)

    def test_archive_reader(self):
        reader.references()
        mock = prior.sample.ChainReader()
        self.addCleanup(mock.doCleanups)
        mock.setUp()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "PRIVATE-test ?#.sqlite"
        with sqlite3.connect(path) as target:
            mock.db.backup(target)
        target.close()
        before = path.read_bytes()
        previous = prior.head.chains.extract_chains(mock.db, 9359, *mock.args)
        proof = prior.head._read_trace(
            mock.db, mock.args, reader.sp.fingerprint(previous)
        )
        pin = reader.sp.fingerprint(proof)
        for candidate in (pin, "0" * 64):
            emitted = reader.emit((*mock.refs, previous), candidate)
            outcome = subprocess.run(
                [sys.executable, "-BS", "-", path, "9359"],
                input=emitted,
                text=True,
                capture_output=True,
                env={},
                cwd=folder,
            )
            self.assertNotIn("PRIVATE", outcome.stdout + outcome.stderr)
            self.assertEqual(before, path.read_bytes())
            if candidate == pin:
                self.assertEqual(outcome.returncode, 0)
                self.assertEqual(json.loads(outcome.stdout)["regions"], [])
            else:
                self.assertNotEqual(outcome.returncode, 0)
                self.assertEqual(outcome.stdout, "")
