"""Synthetic live additions receipts for the two-node collector."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_proof as reader
from scripts.openbind.profiling import verify_adds_control as control
from scripts.openbind.profiling import verify_bias_adds as original
from scripts.openbind.profiling.test_verify_adds_control import example


def rows(rank):
    records = []
    for step in range(201, 206):
        proof = example(rank, step)
        proof["rotating"] = 2 + (16 * (step - 201) + rank) % 23
        for hooks in proof["hooks"].values():
            hooks[0]["position"] = proof["rotating"]
        records.append(dict(rank=rank, step=step, proof=proof))
    return records


SUMMARY = dict(
    proofs=80,
    eligible=80,
    positions=24,
    sampled=160,
    bf16_hooks=320,
    rng_checks=160,
    forward=1920,
    recompute=1920,
    exact_tensors=3360,
    disabled_output_mismatches=0,
    disabled_q_mismatches=0,
    disabled_q_max_relative_l2=0.0,
    peak_allocated_bytes=57 * 2**30,
)


class Proof(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.attempt = self.root / "attempt"
        for rank in reversed(range(16)):
            path = self.path(rank)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(rows(rank)))

    def path(self, rank):
        return self.attempt / f"rank-{rank}/adds-checks.json"

    def reject(self):
        with self.assertRaises(ValueError):
            reader.collect(self.attempt)

    def test_order_and_scope(self):
        self.path(4).with_name("update-checks.json").touch()
        prior = original.positions
        with patch.object(control, "validate", wraps=control.validate) as observe:
            self.assertEqual(reader.collect(self.attempt), SUMMARY)
        self.assertIs(original.positions, prior)
        self.assertEqual(
            [
                (call.kwargs["rank"], call.kwargs["step"])
                for call in observe.call_args_list
            ],
            [(r, s) for r in range(16) for s in range(201, 206)],
        )
        self.assertEqual(reader.positions(15, 205), (1, 12))
        self.assertEqual(reader.positions(0, 202), (1, 18))
        for args in ((16, 201), (False, 201), (1, 200), (8, 206), (1, 201.0)):
            with self.assertRaises(ValueError):
                reader.positions(*args)
        data = rows(0)
        data[1]["proof"] = example(0, 202)  # Stale eight-rank rotation.
        self.path(0).write_text(json.dumps(data))
        self.reject()
        self.assertIs(original.positions, prior)

    def test_diagnostic_is_observational(self):
        data = rows(14)
        for i, row in enumerate(data):
            proof = row["proof"]
            proof["peak_allocated_bytes"] += i
            disabled = proof["comparisons"]["disabled_live"]
            disabled["q"].update(
                exact=0, bits=5, values=5, relative_l2=(i + 1) / 100, max_abs=0.1
            )
            disabled["output"].update(exact=1, stride_mismatches=1)
        self.path(14).write_text(json.dumps(data))
        self.assertEqual(
            reader.collect(self.attempt),
            SUMMARY
            | dict(
                disabled_output_mismatches=5,
                disabled_q_mismatches=10,
                disabled_q_max_relative_l2=0.05,
                peak_allocated_bytes=57 * 2**30 + 4,
            ),
        )

    def test_rank_and_step(self):
        data = rows(0)
        for malformed in (
            rows(1),
            data[:-1],
            data + data[:1],
            data[:-1] + data[:1],
            [data[0] | dict(proof=rows(1)[0]["proof"]), *data[1:]],
            [data[0] | dict(proof=data[1]["proof"]), *data[1:]],
            [data[0] | dict(rank=False), *data[1:]],
            [data[0] | dict(step=201.0), *data[1:]],
            [data[0] | dict(extra=0), *data[1:]],
        ):
            self.path(0).write_text(json.dumps(malformed))
            self.reject()
        raw = json.dumps(data).replace('"exact": 2', '"exact": 0, "exact": 2', 1)
        self.path(0).write_text(raw)
        self.reject()

    def test_primary_gradients_and_precision(self):
        for pair in control.PAIRS[:3]:
            for eligible in (0, 1):
                data = rows(0)
                proof = data[0]["proof"]
                proof["eligible"] = eligible
                proof["comparisons"][pair]["bias"].update(bits=1, sign_zeros=1, exact=1)
                self.path(0).write_text(json.dumps(data))
                self.reject()
        for change in (dict(enabled=0), dict(dtype=1)):
            data = rows(0)
            for hooks in data[0]["proof"]["hooks"].values():
                hooks[0].update(change)
            self.path(0).write_text(json.dumps(data))
            self.reject()
        for change in (
            dict(rng_checks=1),
            dict(valid_upstream=1, eligible=0),
            dict(peak_allocated_bytes=0),
            dict(forward=23),
        ):
            data = rows(0)
            data[0]["proof"].update(change)
            self.path(0).write_text(json.dumps(data))
            self.reject()

    def test_missing_extra_and_links(self):
        path = self.path(10)
        path.unlink()
        self.reject()
        path.write_text(json.dumps(rows(10)))
        for extra in (
            self.path(16),
            self.path("00"),
            path.with_suffix(".json.bak"),
            path.with_name("head-checks.json"),
            path.with_name("bmm-203.json"),
        ):
            extra.parent.mkdir(exist_ok=True)
            extra.touch()
            self.reject()
            extra.unlink()
            if extra.parent != path.parent:
                extra.parent.rmdir()
        for item in (self.attempt, path.parent, path):
            moved = item.rename(self.root / "removed")
            item.symlink_to(moved)
            self.reject()
            item.unlink()
            moved.rename(item)
        (self.root / "second").hardlink_to(path)
        self.reject()

    def test_check(self):
        self.assertIs(reader.validate(SUMMARY), SUMMARY)
        for key, value in SUMMARY.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.validate(
                    SUMMARY | {key: float(value) if type(value) is int else 0}
                )
        for change in (
            dict(bf16_hooks=319),
            dict(extra=1),
            dict(disabled_output_mismatches=-1),
            dict(disabled_q_mismatches=161),
            dict(disabled_q_max_relative_l2=float("inf")),
            dict(disabled_q_max_relative_l2=0.1),
            dict(peak_allocated_bytes=80 * 2**30 + 1),
        ):
            with self.assertRaises(ValueError):
                reader.validate(SUMMARY | change)
        for arg in (str(self.attempt), "--check"):
            with (
                patch.object(sys, "argv", ["proof", arg]),
                patch.object(sys, "stdin", io.StringIO(json.dumps(SUMMARY))),
                redirect_stdout(io.StringIO()) as output,
            ):
                reader.main()
                self.assertEqual(json.loads(output.getvalue()), SUMMARY)
