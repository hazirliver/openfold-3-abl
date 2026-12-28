"""Offline 60-slot screening checks. Synthetic trials stay in temporary folders."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_decision as decision
from scripts.openbind.profiling.tpf_slot_decision import cost


def fixture():
    proof = cost.read(cost.ROOT, cost.DEEP_WINDOW)
    proof.pop("slot_observer_sha256")
    proof.pop("slot_collectives_sha256")
    proof["job"] = 9672
    for r in proof["slot_memory"]:
        for name in ("verified_slots", "rng_checks", "input_checks"):
            del r[name]
        r.update(restored=2640, copies=7920, native=6600, attention_samples=132)
    return dict(sources=decision.PINS.copy(), proof=proof)


class Decision(unittest.TestCase):
    def test_gate_includes_both_controls_and_forward_overhead(self):
        controls = [
            decision.Window(4900, f, 9200, 10200, 90, 500) for f in (1770, 1780)
        ]
        trial = decision.Window(4790, 1780, 9100, 10100, 90, 500)
        self.assertTrue(decision._passes(controls, trial))
        for other in (
            trial._replace(forward=1781),
            trial._replace(backward=4900, forward=1660),
            trial._replace(outside_wait_sync=9200),
            trial._replace(total=9800, backward=4910),
        ):
            with self.subTest(other=other):
                self.assertFalse(decision._passes(controls, other))

    def test_gated_diagnostic(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for _, name, _ in decision.BASELINES:
            shutil.copy(cost.ROOT / f"{name}.json", root)
        for name in (cost.REPLAY, cost.DEEP_WINDOW):
            shutil.copy(cost.ROOT / f"{name}.json", root)
        for _, name, _ in decision.CONTROLS:
            for suffix in ("pair", "pair-blocks"):
                shutil.copy(cost.ROOT / f"{name}-{suffix}.json", root)
        data = fixture()
        (root / decision.SKIP).write_text(json.dumps(data))
        # The diagnostic still ran the original replay, so comparing with
        # itself as a baseline or crediting the checks would be misleading.
        sync, delivery = decision.economics(data, root)
        self.assertAlmostEqual(sync, -104.151, places=3)
        self.assertAlmostEqual(delivery, -99.593, places=3)
        self.assertFalse(decision.eligible(data, root))
        text = " ".join(decision.report(root).split())
        for expected in (
            "Defer a clean pair",
            "6,575.65 ms",
            "21,120 slots",
            "63,360 device copies",
            "9.582 GiB",
            "111.05 ms",
            "11.05 ms",
            "9.87339 to 9.92356",
            "50.17 ms",
            "+1.02%",
            "cannot establish end-to-end gains",
        ):
            self.assertIn(expected, text)
        path = root / "stack-joint-768-pair-blocks.json"
        blocks = json.loads(path.read_bytes())
        blocks["jobs"].reverse()
        path.write_text(json.dumps(blocks))
        with self.assertRaises(ValueError):
            decision.report(root)
        path = root / "stack-compile-768-phases.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            decision.economics(data, root)

    def test_guarded_evidence(self):
        data = fixture()
        proof = data["proof"]
        for record, key, bad in (
            (data["sources"], "suite.py", "0" * 64),
            (proof, "job", 9665),
            (proof, "verified_draws", 351),
            (proof, "receiver", {}),
            (proof["slot_memory"][0], "copies", 7919),
            (proof["slot_memory"][1], "min_free_bytes", 8 * cost.GIB - 1),
            (proof["slot_memory"][2], "retries", 1),
            (proof["ranks"][5], "reference_seconds", 250.0),
            (proof["phases"]["backward"], "segments", 191),
            (proof["phases"]["pairformer_stack"], "seconds", 1.0),
        ):
            with (
                self.subTest(field=key),
                patch.dict(record, {key: bad}),
                self.assertRaises(ValueError),
            ):
                decision.eligible(data)

    @unittest.skipUnless((cost.ROOT / decision.SKIP).is_file(), "awaiting receipt")
    def test_published(self):
        data = decision.read(cost.ROOT / decision.SKIP)
        text = decision.report()
        self.assertIn("9672 restore", text)
        self.assertEqual("Run a clean pair" in text, decision.eligible(data))
        for saving in decision.economics(data):
            self.assertIn(f"{saving:+.2f}", text)
