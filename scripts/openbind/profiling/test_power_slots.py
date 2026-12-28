"""Offline checks on the six pinned jobs and deliberately reordered slots."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import power_slots as slots


class PowerSlots(unittest.TestCase):
    def test_published(self):
        text = slots.report()
        self.assertIn("**4, 12, 15, 0, 11**", text)
        # The pooled figures exclude job 9888, even on the original placement.
        for phrase in (
            "13,295/42,552 (31.2%)",
            "1,289/1,954 (66.0%)",
            "+20.0 W and +0.29 percentage points",
            "9,087/29,088 (31.2%)",
            "888/1,793 (49.5%)",
            "+11.4 W and +0.14 percentage points",
            "9888 and 9889 (0.997)",
            "9955 and 9954 (0.994)",
            "9893 and 9892 (0.994)",
            "| 9954 | 503.0 / 483.0 | 91.78 / 91.26 | 75.7 / 74.4 | 10.86 / 2.50 |",
        ):
            self.assertIn(phrase, text)
        summaries = [line for line in text.splitlines() if line.startswith("| [")]
        expected = [
            (9888, "431/650", "468.7–507.8 | 5/5 | 1.000"),
            (9889, "404/638", "476.7–516.1 | 4/5 | 0.997"),
            (9955, "413/605", "467.1–506.6 | 5/5 | 0.997"),
            (9954, "472/711", "467.2–507.1 | 4/5 | 0.991"),
            (9893, "427/864", "477.0–511.4 | 3/5 | 0.221"),
            (9892, "461/929", "484.6–517.9 | 3/5 | 0.232"),
        ]
        for line, (job, counts, ranks) in zip(summaries, expected, strict=True):
            self.assertTrue(line.startswith(f"| [{job} "))
            self.assertIn(counts, line)
            self.assertIn(ranks, line)

    def test_choose_once_by_counter_rate(self):
        # Reverse the ranking under both gauge power and raw energy. On each
        # slot the two durations differ, making the unweighted average wrong.
        matrix = []
        for rank in range(16):
            t = 16 - rank
            gauge = 500 - rank
            row = [
                [4, 2, 0, 0, 3 * t, (450 + rank) * 3 * t, gauge, 80],
                [1, 1, 1, 1, t, (540 - 2 * rank) * t, gauge, 100],
            ]
            matrix.append(row * 90)
        matrices = {
            j: matrix if j == 9888 else matrix[::-1]
            for _, _, jobs, _ in slots.CASES
            for j in jobs
        }
        chosen, rows = slots.analyze(matrices)
        self.assertEqual(chosen, [15, 14, 13, 12, 11])
        self.assertEqual(rows[9888]["selected"]["gpu"], 85)
        self.assertEqual(rows[9888]["selected"]["full_near_pct"], 20)
        self.assertEqual(rows[9888]["high"], 476.25)
        self.assertEqual(rows[9889]["overlap"], 0)
        self.assertAlmostEqual(rows[9889]["rho"], -1)
        self.assertAlmostEqual(rows[9954]["within"], 1)
        self.assertLess(rows[9889]["selected"]["counter_w"], rows[9889]["low"] + 1)
        self.assertEqual(rows[9889]["selected"]["samples"], 5 * 90 * 5)
        matrices[9893] = matrix[:-1]
        with self.assertRaises(ValueError):
            slots.analyze(matrices)

    def test_weights(self):
        rows = [
            dict(x=dict(seconds=1, joules=600, gpu=70, samples=7), y=dict(samples=3)),
            dict(x=dict(seconds=3, joules=1200, gpu=90, samples=3), y=dict(samples=27)),
        ]
        self.assertEqual(slots._pooled(rows, "x"), (450, 85))
        groups = [dict(selected=r["x"], remaining=r["y"]) for r in rows]
        self.assertEqual(slots._share(groups, "samples"), "10/40 (25.0%)")

    def test_reject_drift(self):
        original = slots.card.read

        def reject(name, row):
            def read(path):
                return row if path.name == name else original(path)

            with patch.object(slots.card, "read", read), self.assertRaises(ValueError):
                slots.load()

        for spec, reader, _, _ in slots.CASES:
            name = f"{spec.panel}-power.json"
            matrix = original(slots.card.ROOT / name)
            with self.subTest(panel=spec.panel):
                reject(name, matrix | dict(columns=matrix["columns"][::-1]))
                reject(name, matrix | dict(draws="0" * 64))
                # Shuffle two sample count tuples without changing timing,
                # activity, energy, node totals, rank blocks or sensor totals.
                board = matrix[spec.roles[0]][0]
                first = board[0]
                other = next(cell for cell in board if first[:4] != cell[:4])
                first[:4], other[:4] = other[:4], first[:4]
                with patch.object(reader, "MATRIX", ""):
                    reader.check(matrix, candidate=True)
                reject(name, matrix)
        spec = slots.card.INDEX16
        name = spec.timing + ".json"
        pair = original(slots.card.ROOT / name)
        reject(name, pair | dict(same_reference_placement=False))
        block_name = spec.timing + "-blocks.json"
        blocks = original(slots.card.ROOT / block_name)
        blocks["rank_seconds"][0][1][0] += 1
        reject(block_name, blocks)
