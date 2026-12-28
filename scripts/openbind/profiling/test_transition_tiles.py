"""CPU-only parity and offline receipt tests for the transition tile screen."""

import importlib.util
import json
import unittest

from scripts.openbind.profiling import check_transition_tiles as probe


def example(*, sweep=False):
    """Balanced mock H100 report. Warmups and paired differences are distinct."""
    arms, comparisons = {}, {}
    strips = (
        ("tile4096", 4096, 12),
        ("tile8192", 8192, 24),
        ("tile16384", 16384, 48),
    )
    if sweep:
        strips = (
            ("tile16384", 16384, 48),
            ("tile18432", 18432, 54),
            ("tile24576", 24576, 72),
            ("tile32768", 32768, 96),
            ("tile49152", 49152, 144),
            ("tile65536", 65536, 192),
            ("tile98304", 98304, 288),
        )
    for name, rows, mib in (("full", 589824, 1728), *strips):
        arms[name] = dict(
            tile_rows=rows,
            scratch_mib=mib,
            capture_ms=10.0,
            setup_ms=15.0,
            checks_per_input=(85 if sweep else 37) if name == "full" else 13,
            mismatches=[0, 0],
            max_abs=[0.0, 0.0],
            exact=True,
        )
        if name == "full":
            continue
        pairs = []
        for i in range(24):
            a, b = ((4.0, 1.0), (5.0, 4.0), (6.0, 3.0), (7.0, 8.0))[i % 4]
            pairs.append(
                dict(
                    order=["full", name] if i % 2 == 0 else [name, "full"],
                    input=(i // 2) % 2,
                    warmup=i < 4,
                    ms={"full": 100.0 if i < 4 else a, name: b},
                )
            )
        comparisons[name] = dict(
            pairs=pairs,
            summary=dict(
                median_full_ms=5.5,
                median_tile_ms=3.5,
                median_paired_saved_ms=2.0,
                wins=15,
            ),
        )
    return dict(**probe.metadata(), arms=arms, comparisons=comparisons)


class ReceiptTest(unittest.TestCase):
    def test_sweep_accepts_only_the_requested_grid(self):
        original = example()
        row = json.loads(json.dumps(example(sweep=True)))
        probe.validate(original)
        probe.validate(row, sweep=True)
        with self.assertRaises(ValueError):
            probe.validate(original, sweep=True)
        with self.assertRaises(ValueError):
            probe.validate(row)
        with self.assertRaises(ValueError):
            probe.validate(row, sweep=1)
        for name, arm in row["arms"].items():
            self.assertEqual(589824 % arm["tile_rows"], 0)
            self.assertEqual(arm["checks_per_input"], 85 if name == "full" else 13)
        row["arms"]["full"]["checks_per_input"] = 37
        with self.assertRaises(ValueError):
            probe.validate(row, sweep=True)
        row["arms"]["full"]["checks_per_input"] = 85
        row["arms"]["tile18432"]["scratch_mib"] = 48
        with self.assertRaises(ValueError):
            probe.validate(row, sweep=True)
        probe.validate(original)

    def test_round_trip(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        for tile, case in row["comparisons"].items():
            measured = case["pairs"][4:]
            for index in (0, 1):
                for first in ("full", tile):
                    self.assertEqual(
                        sum(
                            p["input"] == index and p["order"][0] == first
                            for p in measured
                        ),
                        5,
                    )

    def test_no_credit_on_failure(self):
        row = example()
        tile = "tile8192"
        row["arms"][tile].update(exact=False, mismatches=[0, 8], max_abs=[0.0, 0.125])
        with self.assertRaises(ValueError):
            probe.validate(row)
        row["comparisons"][tile]["summary"] = None
        probe.validate(row)
        row["arms"]["full"].update(exact=False, mismatches=[1, 0], max_abs=[None, 0.0])
        with self.assertRaises(ValueError):
            probe.validate(row)
        for case in row["comparisons"].values():
            case["summary"] = None
        probe.validate(row)
        row = example(sweep=True)
        row["arms"]["tile65536"].update(
            exact=False, mismatches=[1, 0], max_abs=[0.0, 0.0]
        )
        with self.assertRaises(ValueError):
            probe.validate(row, sweep=True)
        row["comparisons"]["tile65536"]["summary"] = None
        probe.validate(row, sweep=True)

    def test_invalid_receipts(self):
        arm = ("arms", "tile4096")
        case = ("comparisons", "tile16384")
        for path, value in (
            (("shape", 0), 768),
            (("weights", 2), [512, 128]),
            (("torch",), "other"),
            (("rng_equal",), 1),
            (("private",), "unexpected"),
            ((*arm, "scratch_mib"), 48),
            ((*arm, "capture_ms"), 16.0),
            ((*arm, "setup_ms"), float("inf")),
            ((*arm, "checks_per_input"), 1),
            ((*arm, "exact"), False),
            ((*arm, "mismatches", 0), False),
            ((*arm, "mismatches", 1), 1),
            ((*arm, "max_abs", 1), 0.25),
            ((*case, "pairs", 0, "warmup"), False),
            ((*case, "pairs", 5, "order"), ["full", "tile16384"]),
            ((*case, "pairs", 6, "input"), 0),
            ((*case, "pairs", 7, "ms", "full"), float("nan")),
            ((*case, "pairs", 7, "ms", "tile16384"), True),
            ((*case, "pairs", 8, "extra"), 1),
            ((*case, "summary", "wins"), 20),
            ((*case, "summary", "median_paired_saved_ms"), 3.0),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(row)
        row = example()
        row["comparisons"]["tile4096"]["pairs"].pop()
        with self.assertRaises(ValueError):
            probe.validate(row)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class CpuTest(unittest.TestCase):
    def test_stock_parity_changing_inputs_and_storage(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        state = torch.get_rng_state()
        # Scale only the row axis, retaining each sweep arm's exact strip count.
        samples, weights = probe.fixture("cpu", 589824 // 512)
        self.assertEqual(
            [list(w.shape) for w in weights], [[512, 128], [512, 128], [128, 512]]
        )
        expected = [probe.reference(x, weights) for x in samples]
        self.assertFalse(torch.equal(*expected))
        saved = [w.clone() for w in weights]
        x = torch.empty_like(samples[0])
        sizes, _ = probe.configurations(True)
        for rows in (4, 8, 16, *(size // 512 for size in sizes.values())):
            out, scratch = probe.allocate(x, rows)
            self.assertEqual(sum(t.nbytes for t in scratch), rows * 512 * 6)
            self.assertEqual(len({t.data_ptr() for t in [x, out, *scratch]}), 5)
            arm = dict(mismatches=[0, 0], max_abs=[0.0, 0.0])
            for i in (0, 1, 0):
                for t in [out, *scratch]:
                    t.fill_(float("nan"))
                x.copy_(samples[i])
                probe.forward(x, weights, out, scratch)
                probe.observe(arm, i, out, expected[i])
                self.assertTrue(arm["exact"])
                self.assertTrue(torch.equal(x, samples[i]))
                self.assertTrue(
                    torch.equal(out.view(torch.int16), expected[i].view(torch.int16))
                )
            self.assertEqual(arm["max_abs"], [0.0, 0.0])
        for actual, original in zip(weights, saved, strict=True):
            self.assertTrue(torch.equal(actual, original))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            probe.allocate(x, 7)

    def test_mismatch_tracking_is_bitwise_and_monotonic(self):
        import torch

        arm = dict(mismatches=[0, 0], max_abs=[0.0, 0.0])
        ref = torch.zeros(2, dtype=torch.bfloat16)
        probe.observe(arm, 0, -ref, ref)
        self.assertFalse(arm["exact"])
        self.assertEqual(arm["mismatches"], [2, 0])
        self.assertEqual(arm["max_abs"], [0.0, 0.0])
        probe.observe(arm, 0, ref + 2, ref)
        probe.observe(arm, 0, ref, ref)
        probe.observe(arm, 1, ref + float("nan"), ref)
        self.assertFalse(arm["exact"])
        self.assertEqual(arm["mismatches"], [2, 2])
        self.assertEqual(arm["max_abs"], [2.0, None])


if __name__ == "__main__":
    unittest.main()
