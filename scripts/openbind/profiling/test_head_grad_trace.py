"""Check trace coverage, disjoint copy budgets and read-only transport."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import head_grad_trace as head
from scripts.openbind.profiling import test_stack_chains as sample

COPY = head.chains.KEYS["B"]
GEMM = head.chains.KEYS["G"]
BMM = tuple(head.chains.KEYS[k] for k in "CCBBG")
TRIPLE = (COPY, GEMM, GEMM) * 3
SEQ = head.SEQUENCE


def stream(keys, step=233, sid=1, start=1, phase="backward"):
    for i, key in enumerate(keys):
        t = start + 100 * i
        yield sid, t, t + i + 1, (step * 100, step * 100 + 100, step, phase), key


def fixture():
    launches = [
        item
        for step in head.sp.sk.STEPS
        for item in stream((COPY,) + SEQ + TRIPLE + BMM, step=step, start=step * 10000)
    ]
    return head.contexts(launches), head.chains.scan(launches)


class Context(unittest.TestCase):
    def test_bmm_is_separate_and_gemms_are_free(self):
        data, previous = fixture()
        total = head.validate(data, previous, sites=1)
        self.assertEqual(total["anchors"], 5)
        self.assertEqual(total["shape"], 30)
        self.assertEqual(total["bmm"], 10)
        self.assertEqual(total["before"], 5)
        self.assertEqual(total["after"], 15)
        self.assertEqual(total["triples"], 5)
        self.assertEqual(total["triple_ns"], (11 + 14 + 17) * 5)
        self.assertEqual(total["bmm_ns"], (22 + 23) * 5)
        (g,) = data["groups"]
        self.assertEqual(g["offsets"], [1, 4, 7])
        self.assertEqual(g["copy_ns"], [55, 70, 85])
        self.assertEqual([v[0] for v in g["gemms"]], [2, 3, 5, 6, 8, 9, 14])
        self.assertEqual(g["gemms"][0], [2, GEMM[1], *GEMM[2]])

    def test_windows_stop_at_neighbor(self):
        data = head.contexts(stream(SEQ + TRIPLE + SEQ + TRIPLE))
        first = data["by_step"][0]
        self.assertEqual(first["anchors"], 2)
        self.assertEqual(first["before"], 3)
        self.assertEqual(first["after"], 6)
        self.assertEqual(first["triples"], 2)
        self.assertEqual(first["shape_ns"], first["triple_ns"])
        (group,) = data["groups"]
        self.assertEqual(group["count"], 2)
        self.assertEqual(len(group["gemms"]), 6)

    def test_report_partitions_all_sites(self):
        launches = [
            item
            for step in head.sp.sk.STEPS
            for item in stream(
                (SEQ + TRIPLE) * 104 + BMM, step=step, start=step * 1000000
            )
        ]
        data, old = head.contexts(launches), head.chains.scan(launches)
        text = head.report(data, old)
        self.assertIn("| 233 | 104 | 309 | 312 | 104 |", text)
        self.assertIn("Other copies took 0.00 ms", text)
        self.assertNotIn(GEMM[1], text)
        self.assertEqual(head.validate(data, old)["triples"], 520)

    def test_exact_offsets_and_no_partial_credit(self):
        for offsets, groups in (
            ([1, 2, 32], 1),
            ([1, 2, 33], 0),
            ([1, 2, 3, 4], 0),
            ([], 0),
        ):
            after = tuple(COPY if i in offsets else GEMM for i in range(1, 34))
            data = head.contexts(stream(SEQ + after))
            self.assertEqual(len(data["groups"]), groups)
            row = data["by_step"][0]
            self.assertEqual(row["after"], sum(i <= 32 for i in offsets))
            self.assertEqual(bool(row["triple_ns"]), bool(groups))

    def test_no_join_across_boundaries(self):
        first = list(stream(SEQ + TRIPLE[:6]))
        for kwargs in (dict(step=234), dict(sid=2), dict(phase="aux_heads")):
            data = head.contexts([*first, *stream(TRIPLE[6:], start=2000, **kwargs)])
            self.assertEqual(data["groups"], [])
        middle = list(stream((GEMM,), start=1700, phase="aux_heads"))
        end = list(stream(TRIPLE[6:], start=2000))
        self.assertEqual(head.contexts(first + middle + end)["groups"], [])
        # An intervening kernel on a separate stream leaves the group intact.
        middle = list(stream((GEMM,), start=1700, sid=2))
        self.assertEqual(len(head.contexts(first + middle + end)["groups"]), 1)
        with self.assertRaises(ValueError):
            head.contexts(first + list(stream((COPY,), start=5)))

    def test_all_four_waves_and_reduction_geometry_required(self):
        family, sha, _ = head.FOLD
        for seq in (
            SEQ[2:],
            SEQ[:-1] + ((family, sha, (18432, 1, 1, 256, 1, 1)),),
            SEQ[:3] + (GEMM,) + SEQ[3:],
        ):
            data = head.contexts(stream(seq + TRIPLE))
            self.assertEqual(data["by_step"][0]["anchors"], 0)
            self.assertEqual(data["groups"], [])

    def test_tampering(self):
        data, previous = fixture()
        # Moving the one unrelated copy into an after window would
        # invalidate its triple, even with reconciled row sums.
        extra = deepcopy(data)
        extra["by_step"][0]["after"] += 1
        extra["by_step"][0]["after_ns"] += 1
        with self.assertRaises(ValueError):
            head.validate(extra, previous, sites=1)
        for field in (
            "shape",
            "bmm",
            "shape_ns",
            "bmm_ns",
            "waves",
            "last",
            "folds",
            "anchors",
            "triples",
            "triple_ns",
            "after_ns",
        ):
            changed = deepcopy(data)
            changed["by_step"][3][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                head.validate(changed, previous, sites=1)
        for field, value in (
            ("offsets", [1, 1, 7]),
            ("offsets", [True, 4, 7]),
            ("offsets", [1, 4, 33]),
            ("gemms", [[1, GEMM[1], *GEMM[2]]]),
            ("gemms", [[2, "private", *GEMM[2]]]),
            ("count", True),
            ("copy_ns", [55, 70, 86]),
            ("extra", 1),
        ):
            changed = deepcopy(data)
            changed["groups"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                head.validate(changed, previous, sites=1)


class Reader(unittest.TestCase):
    def test_cli_pins_offsets_and_launch_geometry(self):
        archive = head.ROOT / "head-grad-768-trace.json"
        data = json.loads(archive.read_bytes())
        _, _, prior = head.references()
        shifted, reshaped = deepcopy(data), deepcopy(data)
        shifted["groups"][0]["offsets"][0] = 1
        reshaped["groups"][0]["gemms"][0][2] = 1
        for mode, expected in (
            ("--check", archive),
            ("--report", archive.with_suffix(".md")),
        ):
            for row in (data, shifted, reshaped):
                # All variants still satisfy the numeric totals and schema.
                head.validate(row, prior)
                result = subprocess.run(
                    [sys.executable, "-BS", "-m", head.__name__, mode],
                    cwd=Path(head.__file__).resolve().parents[3],
                    input=json.dumps(row, sort_keys=True).encode(),
                    capture_output=True,
                )
                if row is data:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if mode == "--check":
                        self.assertEqual(json.loads(result.stdout), data)
                    else:
                        self.assertEqual(result.stdout, expected.read_bytes())
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, b"")

    def test_sequence_and_schedule(self):
        ref, patterns, prior = head.references()
        self.assertEqual(ref["job"], 9359)
        raw = json.loads((head.ROOT / "attention-768.json").read_bytes())
        self.assertEqual(raw["job_id"], 8943)
        launches = raw["profiles"]["turbo"]["entries"][5:14]
        self.assertEqual(
            tuple((k["id"], tuple(k["geometry"])) for k in launches),
            tuple(k[1:] for k in SEQ),
        )
        bound = prior["phases"]["backward"]["bf16"]["total"]
        self.assertEqual(bound["shape_ns"] - bound["full_copy_ns"], 384199639)
        compile(head.emit(ref, patterns, prior), "<stdin>", "exec")

    def test_read_only_emission_and_reference_checks(self):
        mock = sample.ChainReader()
        self.addCleanup(mock.doCleanups)
        mock.setUp()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "PRIVATE-test ?#.sqlite"
        target = sqlite3.connect(path)
        mock.db.backup(target)
        target.close()
        before = path.read_bytes()
        previous = head.chains.extract_chains(mock.db, 9359, *mock.args)

        def run(prior, job):
            source = head.emit(*mock.refs, prior)
            self.assertNotIn("PRIVATE", source)
            result = subprocess.run(
                [sys.executable, "-BS", "-", path, str(job)],
                input=source,
                capture_output=True,
                text=True,
                cwd=folder,
                env={},
            )
            self.assertEqual(before, path.read_bytes())
            self.assertNotIn("PRIVATE", result.stdout + result.stderr)
            return result

        good = run(previous, 9359)
        self.assertEqual(good.returncode, 0)
        data = json.loads(good.stdout)
        self.assertEqual(head.validate(data, previous, sites=0)["bmm"], 20)
        self.assertEqual(
            data, head._read_trace(mock.db, mock.args, head.sp.fingerprint(previous))
        )
        with self.assertRaises(ValueError):
            head.validate(data, previous)
        for old, job in ((previous, 9358), (dict(previous, rank=1), 9359)):
            bad = run(old, job)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")
            self.assertEqual(
                bad.stderr.strip(), "Head gradient trace verification failed"
            )
