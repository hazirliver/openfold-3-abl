"""Synthetic current-stream delays, bracket checks and rank migration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import aux_queue_clock as reader
from scripts.openbind.profiling import phase_energy, rerun
from scripts.openbind.profiling.test_phase_clock import BASE
from scripts.openbind.profiling.test_phase_energy import observer


def example(rank=0):
    """A 1s/update clock matching test_phase_energy.observer."""
    spans = []
    host_sync = 730 + rank * 16
    # Rank seven reaches the host barrier last. Rank six is close behind
    # with a much shorter queue and arrives last on the calibrated streams.
    gpu_sync = 870 if rank == 6 else host_sync + 2
    for step in reader.STEPS:
        base = 1000 * (step - 221)
        for label, a, b, x, y in (
            ("_rollout", 50, 335, 51, 336),
            ("sample_diffusion", 60, 90, 61, 91),
            ("aux_heads", 100, 330, 101, 331),
            ("aux_embedding", 115, 140, 117, 320 if rank == 7 else 160),
            ("post_rollout", 340, 500, 341, 501),
            ("_train_diffusion", 510, 530, 511, 531),
            ("loss", 540, 555, 541, 556),
            ("backward", 560, 710, 561, 711),
            ("_sync_and_average_grads", host_sync, 920, gpu_sync, 921),
            ("adam", 930, 945, 931, 946),
        ):
            spans.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[BASE + (base + t) * 1_000_000 for t in (a, b)],
                    cuda_ms=[float(base + t) for t in (x, y)],
                )
            )
    return dict(
        version=1,
        start_ns=[BASE, BASE],
        end_ns=[BASE + 24 * 10**9] * 2,
        elapsed_ms=24000.0,
        drift_ns=0,
        uncertainty_ns=0,
        spans=spans,
    )


class Queue(unittest.TestCase):
    def test_calibrated_queue_and_critical_migration(self):
        records = [example(r) for r in range(8)]
        result = reader.summarize(records)
        self.assertEqual(
            (result["first"], result["last"], result["rank_updates"]), (221, 244, 192)
        )
        self.assertEqual(result["means"]["queued_ms"], 40)
        self.assertEqual(result["means"]["cap_ms"], 37.5)
        self.assertEqual(result["host"]["changed_last"], 24)
        self.assertEqual(result["host"]["at_least_150ms"], 0)
        self.assertEqual(result["stream"]["changed_last"], 0)
        self.assertEqual(result["stream"]["reselected_ms"], 20)
        for step, row in zip(reader.STEPS, result["steps"], strict=True):
            self.assertEqual(row["step"], step)
            self.assertEqual(row["queued_ms"], [20] * 7 + [180])
            self.assertEqual(row["post_host_ms"], [160] * 8)
            self.assertEqual(row["cap_ms"], [20] * 7 + [160])
            self.assertEqual(
                row["host"],
                dict(
                    first_rank=0,
                    last_rank=7,
                    shifted_last_rank=6,
                    spread_ms=112,
                    first_cap_ms=20,
                    last_cap_ms=160,
                    reselected_ms=36,
                    pre_post_reselected_ms=36,
                ),
            )
            self.assertEqual(row["stream"]["last_rank"], 6)
        raw = json.dumps(result, allow_nan=False)
        for token in (str(BASE), "host_ns", "cuda_ms", "start_ns"):
            self.assertNotIn(token, raw)

    def test_existing_overlap_and_rounding(self):
        record = example(7)
        # The host returns and starts the next phase before queued work ends.
        for span in record["spans"]:
            if span["label"] in ("_rollout", "aux_heads"):
                span["host_ns"][1] -= 100_000_000
            elif span["label"] == "post_rollout":
                span["host_ns"][0] -= 100_000_000
        self.assertIs(reader.validate(record), record)
        result = reader.summarize([record] * 8)
        self.assertEqual(result["means"]["cap_ms"], 180)
        self.assertEqual(result["host"]["at_least_150ms"], 24)
        self.assertEqual(result["host"]["pre_post_reselected_ms"], 100)
        record = example()
        record["end_ns"][1] += 40
        record.update(drift_ns=20, uncertainty_ns=20)
        record["spans"][3]["cuda_ms"][1] = 139.99999
        result = reader.summarize([record] * 8)
        self.assertEqual(result["negative_delays"], 8)
        self.assertEqual(result["steps"][0]["cap_ms"], [0] * 8)
        self.assertEqual(result["max_abs_drift_ms"], 20e-6)

    def test_missing_misnested_or_crossing(self):
        for label in reader.LABELS:
            record = example()
            record["spans"] = [
                s
                for s in record["spans"]
                if not (s["step"] == 230 and s["label"] == label)
            ]
            with self.subTest(label=label), self.assertRaises(ValueError):
                reader.validate(record)
        for index, axis, pair in (
            (3, "host_ns", [BASE + 102_000_000, BASE + 331_000_000]),
            (3, "cuda_ms", [117.0, 333.0]),
            (4, "cuda_ms", [320.0, 501.0]),
            (4, "host_ns", [BASE + 340_000_000] * 2),
        ):
            record = example()
            record["spans"][index][axis] = pair
            with self.assertRaises(ValueError):
                reader.validate(record)
        with self.assertRaises(ValueError):
            reader.summarize([example()] * 7)
        shifted = example()
        for values in [
            shifted["start_ns"],
            shifted["end_ns"],
            *(s["host_ns"] for s in shifted["spans"]),
        ]:
            values[:] = [v + 2 * 10**9 for v in values]
        with self.assertRaises(ValueError):
            reader.summarize([example()] * 7 + [shifted])

    def test_energy_and_staged_gate(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        tools = root / "candidate/src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        source = tools / "aux_queue_clock.py"
        source.write_bytes(Path(reader.__file__).read_bytes())
        folder = root / "observations/candidate-phases"
        folder.mkdir(parents=True)
        for rank in range(8):
            for name, record in (("gpu", observer(rank)), ("phase", example(rank))):
                (folder / f"{name}-{rank:05d}.json").write_text(json.dumps(record))
        energy = phase_energy.summarize(folder, 100)
        self.assertEqual(energy["phases"]["aux_embedding"]["segments"], 192)
        self.assertEqual(energy["phases"]["post_rollout"]["segments"], 192)
        energy.update(
            job=100,
            reference_job=9310,
            verified_draws=352,
            compiled_calls=11264,
            receiver={},
        )
        pin = rerun.sha(source)
        plan = dict(
            nodes=1,
            per_node=8,
            receiver_sha256=rerun.RECEIVER_SHA256,
            aux_queue_sha256=pin,
        )
        path = root / "plan.json"
        path.write_text(json.dumps(plan))
        with (
            patch.object(phase_energy, "__file__", str(tools / "phase_energy.py")),
            patch.object(phase_energy, "extract", return_value=energy) as verify,
            patch.object(rerun, "AUX_QUEUE_SHA256", pin, create=True),
        ):
            result = reader.extract(root, 100)
            verify.assert_called_once_with(root, 100)
            self.assertEqual(result["watts"], 500)
            self.assertEqual(result["compiled_calls"], 11264)
            energy["sync_windows"][7]["host"]["arrival_spread_ms"] += 1
            with self.assertRaises(ValueError):
                reader.extract(root, 100)
            energy["sync_windows"][7]["host"]["arrival_spread_ms"] -= 1
            for changes in (dict(aux_queue_sha256="f" * 64), dict(nodes=2, per_node=4)):
                path.write_text(json.dumps(plan | changes))
                with self.assertRaises(ValueError):
                    reader.extract(root, 100)
            path.write_text(json.dumps(plan))
            source.write_text("changed")
            with self.assertRaises(ValueError):
                reader.extract(root, 100)
