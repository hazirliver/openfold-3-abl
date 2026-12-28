"""CPU fixtures for the replay join, queue response and narrow export."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_size
from scripts.openbind.profiling import zip_phase_report as report
from scripts.openbind.profiling import zip_phase_size as size
from scripts.openbind.profiling.phase_followup import numeric
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_phase_clock import example


def fixture():
    s06 = [{} for _ in range(8)]
    matrix = []
    for step in range(221, 330):
        batch = []
        for r in range(8):
            n = 500 + 100 * r
            tokens = 300 + r
            s06[r][str(step)] = dict(
                counts=dict(token_mask=tokens, atom_mask=n), dims=dict(atom_mask=[n])
            )
            # Common variation across steps is removed by centering.
            common = (step - 220) * 1_000_000
            batch.append(
                [
                    tokens,
                    2_000_000_000 + n**2 + 3 * common,
                    100_000_000 + n**2 + common,
                    800_000_000 - n**2 + common,
                    (r - 5) * 5_000_000,
                ]
            )
        matrix.append(batch)
    proof = {
        s: dict(
            job=j,
            phases=dict(loss=dict(seconds=900), backward=dict(seconds=1800)),
            sync=dict(stream=dict(arrival_spread_ms=150)),
        )
        for s, j in (("baseline", 9594), ("candidate", 9595))
    }
    raw = dict(
        proof=copy.deepcopy(proof), baseline=matrix, candidate=copy.deepcopy(matrix)
    )
    anchors = [
        dict(job=9058, atoms=4401, normalized_ms=60.0),
        dict(job=9238, atoms=4401, normalized_ms=190.0, cold_ms=58000.0),
        dict(job=9240, atoms=14388, normalized_ms=180.0, cold_ms=58500.0),
    ]
    return raw, proof, s06, anchors


class PhaseSizeTest(unittest.TestCase):
    def test_inherited_shift_and_new_last(self):
        # The observed last rank saves 9 ms. The other saves 1 ms and
        # becomes latest. One ms of ready lead survives on that rank.
        batch = [
            [384, 100_000_000, 20_000_000, 30_000_000, -10_000_000],
            [384, 97_000_000, 20_000_000, 30_000_000, -1_000_000],
        ]
        rows, ns = [batch, batch], [[4401, 1467]] * 2
        result = size.project(rows, ns, dict(normalized_ms=9.0, cold_ms=10.0))
        self.assertEqual(result["fixed_last_ms"], 9)
        # Step 1 saves 4 ms. The final lead is 5, 7 or 8 ms after step 2.
        q = result["queue"]
        self.assertEqual([r["tau"] for r in q], [0, 0.5, 1])
        self.assertEqual([r["ms_per_update"] for r in q], [2.5, 3.5, 4])
        self.assertEqual([r["payback_updates"] for r in q], [4, 3, 3])
        self.assertEqual([r["changed"] for r in q], [2] * 3)
        batch[1][4] = 8_000_000
        late = size.project(rows, ns, dict(normalized_ms=9))["queue"]
        self.assertEqual([r["ms_per_update"] for r in late], [2, 3, 4])
        zero = size.project(rows, ns, dict(normalized_ms=0))["queue"]
        self.assertTrue(all(r["ms_per_update"] == r["changed"] == 0 for r in zero))
        with self.assertRaises(ValueError):
            size.project(rows, ns, dict(normalized_ms=100))

    def test_centered_correlations_and_no_queue_loss(self):
        raw, proof, s06, anchors = fixture()
        data = size.analyze(raw, proof, s06, anchors)
        self.assertTrue(numeric(data))
        self.assertEqual(data["rank_updates"], 872)
        self.assertEqual(data["mean_n"], 850)
        a = data["baseline"]
        self.assertEqual(a["mean_last_n"], 1200)
        self.assertEqual(a["late_draws"], 218)
        self.assertAlmostEqual(a["loss_r"], 1)
        self.assertAlmostEqual(a["backward_r"], -1)
        self.assertAlmostEqual(a["arrival_r"], 1)
        windows = [
            ([dict(arrival=r[1] / 1e6) for r in batch], list(range(500, 1201, 100)))
            for batch in raw["baseline"]
        ]
        for projection, anchor in zip(a["projections"], anchors, strict=True):
            fixed, new, changed = hopper_size.raw(windows, anchor["normalized_ms"])
            self.assertAlmostEqual(fixed, projection["fixed_last_ms"])
            self.assertAlmostEqual(new, projection["queue"][-1]["ms_per_update"])
            self.assertEqual(changed, projection["queue"][-1]["changed"])
        verified = size.validate(json.loads(size.canonical(data)), proof, s06, anchors)
        text = size.render(verified)
        self.assertIn("cannot establish draw identity", text)
        self.assertIn("9595 | Compile 14,388", text)
        self.assertIn("Payback updates", text)

    def test_fail_closed(self):
        for path, value in (
            (("proof", "baseline", "job"), 9595),
            (("proof", "candidate", "job"), 9595.0),
            (("unexpected",), "private"),
            (("baseline", 0), []),
            (("candidate", 108, 7, 0), 384),
            (("candidate", 0, 0, 1), 100),
            (("baseline", 1, 2, 2), True),
            (("baseline", 1, 2, 3), 0),
            (("baseline", 1, 2, 4), 1.0),
            (("baseline", 1, 2, 4), 10**16),
        ):
            raw, *args = fixture()
            target = raw
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                size.analyze(raw, *args)
        raw, proof, s06, anchors = fixture()
        result = size.analyze(raw, proof, s06, anchors)
        result["baseline"]["matrix"][0][0][4] -= 1
        with self.assertRaises(ValueError):
            size.validate(result, proof, s06, anchors)
        result = size.analyze(raw, proof, s06, anchors)
        result["candidate"]["projections"][1]["queue"][1]["payback_updates"] += 1
        with self.assertRaises(ValueError):
            size.validate(result, proof, s06, anchors)
        s06[0]["221"]["dims"]["atom_mask"][0] += 1
        with self.assertRaises(ValueError):
            size.analyze(raw, proof, s06, anchors)

    def test_narrow_reader(self):
        proof = dict(baseline=dict(job=9594), candidate=dict(job=9595))
        samples = {
            step: [dict(valid_tokens=300 + r, unused="private") for r in range(8)]
            for step in report.STEPS
        }
        run = (None, samples, None, list(report.STEPS), None)
        clocks = [example(r) for r in range(8)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for rank in range(8):
                path = root / f"rank-{rank}/receiver.json"
                path.parent.mkdir()
                row = record(rank, 200)
                for d in row["deliveries"]["draws"]:
                    d["ready_minus_request_ns"] = -d["ordinal"]
                path.write_text(json.dumps(row))
            with (
                patch.object(report, "extract", return_value=proof) as extract,
                patch.object(
                    report.graph_depth, "receipt_paths", return_value=(root, root)
                ),
                patch.object(report.compare_runs, "load_run", return_value=run),
                patch.object(report.clock, "check", return_value=clocks),
            ):
                raw = size.collect(report, root, (9594, 9595))
                extract.assert_called_once_with(root, 9594, 9595)
                with self.assertRaises(ValueError):
                    size.collect(report, root, (9595, 9594))
                path.write_text('{"rank":7,' + path.read_text()[1:])
                with self.assertRaises(ValueError):
                    size.collect(report, root, (9594, 9595))
        self.assertTrue(numeric(raw))
        self.assertEqual(
            raw["baseline"][0][2], [302, 860000002, 30000000, 180000000, -21]
        )
        self.assertEqual(
            raw["candidate"][-1][7], [307, 960000007, 30000000, 180000000, -129]
        )
        self.assertNotIn(str(root), size.canonical(raw))

    def test_emitted_reader_rejects_wrong_jobs(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-", "9595", "9594"],
            input=size.emit(),
            text=True,
            capture_output=True,
            cwd=Path(__file__).resolve().parents[3],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "Invalid phase size capture")

    def test_archive_when_available(self):
        latest = size.ROOT / "hopper-20261225"
        if not (size.ROOT / "h100-20261223/exports/dims.json").is_file():
            self.skipTest("S06 shapes were omitted from the bundle")
        s06, anchors = size.calibration(size.ROOT)
        actual = [round(a["normalized_ms"], 2) for a in anchors]
        self.assertEqual(actual, [66.69, 192.44, 183.02])
        self.assertEqual(
            [round(a["cold_ms"] / 1000, 2) for a in anchors[1:]], [58.4, 58.6]
        )
        raw, proof, _, _ = fixture()
        for side in size.SIDES:
            for i, step in enumerate(size.WINDOW):
                for r in size.RANKS:
                    tokens = s06[r][str(step)]["counts"]["token_mask"]
                    raw[side][i][r][0] = tokens
        result = size.analyze(raw, proof, s06, anchors)
        self.assertEqual(result["full_tokens"], 626)
        self.assertEqual((result["min_n"], result["max_n"]), (342, 6847))
        self.assertAlmostEqual(result["mean_n"], 2744.302752293578)
        path = latest / "zip-wide-12-suffix-phase-size.json"
        if path.is_file():
            size.validate(json.loads(path.read_text()), *size.inputs(size.ROOT))
