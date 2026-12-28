"""Synthetic gate receipts, including rejected numerical and hardware screens."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from itertools import pairwise, permutations

from scripts.openbind.profiling import output_gate_receipt as gate


def example():
    kernels = {
        arm: {
            mode: dict(
                registers=90,
                spills=0,
                shared_bytes=32768 if arm == gate.ARMS[2] else 49152,
                ptx_wgmma=8,
                sass_hgmma=8,
                local_ops=0,
            )
            for mode in gate.MODES[:2]
        }
        for arm in gate.ARMS[2:]
    }
    cases = []
    for mode in gate.MODES:
        pairs = []
        for i in range(gate.WARMUP + gate.PAIRS):
            order = gate.schedule(i)
            measurements = {}
            for arm in order:
                f = dict(zip(gate.ARMS, (1.0, 0.875, 0.75, 0.625), strict=True))[arm]
                b = 0.0 if mode == "no_grad" else 0.75
                if mode == "checkpoint":
                    b += f
                measurements[arm] = dict(
                    forward_ms=f,
                    backward_ms=b,
                    total_ms=f + b,
                    extra_peak_mib=768.0 if arm == "native" else 576.0,
                    mismatches=dict.fromkeys(
                        gate.FIELDS[:1] if mode == "no_grad" else gate.FIELDS, 0
                    ),
                )
            pairs.append(
                dict(
                    order=order,
                    warmup=i < gate.WARMUP,
                    rng_equal=True,
                    inputs_unchanged=True,
                    measurements=measurements,
                )
            )
        cases.append(dict(mode=mode, pairs=pairs))
    return dict(
        **gate.metadata(),
        sweeps={label: dict(y=0, da=0, do=0) for label in ("unit", "varying")},
        kernels=kernels,
        cases=cases,
        summary=gate.summarize(cases, kernels),
    )


def refresh(row):
    row["summary"] = gate.summarize(row["cases"], row["kernels"])
    return gate.validate(row)["summary"]


class GateReceipt(unittest.TestCase):
    def test_balanced_order_and_neighbors(self):
        for start, count in ((0, 4), (4, 24)):
            orders = [gate.schedule(i) for i in range(start, start + count)]
            for slot in zip(*orders, strict=True):
                self.assertEqual(Counter(slot), dict.fromkeys(gate.ARMS, count // 4))
            edges = Counter(pair for order in orders for pair in pairwise(order))
            self.assertEqual(
                edges, dict.fromkeys(permutations(gate.ARMS, 2), count // 4)
            )
        for bad in (-1, True, 28, 1.5):
            with self.assertRaises(ValueError):
                gate.schedule(bad)

    def test_reference_counts_and_projection(self):
        from scripts.openbind.profiling import tpf_joint_impact as impact

        row = json.loads(json.dumps(example(), allow_nan=False))
        self.assertIs(gate.validate(row), row)
        counts = json.loads((impact.ROOT / "tpf-joint-impact-768.json").read_bytes())
        for k in ("extra_recycles", "schedule_job", "reference_ms_per_update"):
            self.assertEqual(row[k], counts[k])
        self.assertEqual(row["timed_updates"], counts["updates"])
        self.assertEqual(
            row["sites"] * (row["extra_recycles"] + 2 * row["timed_updates"]),
            counts["forwards"],
        )
        self.assertEqual(row["sites"] * row["timed_updates"], counts["backwards"])
        samples = {
            a: [[f, 0.75, f + 0.75]] * 24
            for a, f in zip(gate.ARMS, (1.0, 0.875, 0.75, 0.625), strict=True)
        }
        for arm in gate.ARMS[1:]:
            result = row["summary"][arm]
            expected = impact.project(samples, counts, "native", arm)
            for key, v in expected.items():
                self.assertAlmostEqual(result["projected"][key], v)
            self.assertIs(result["eligible"], arm != "pointwise")
            self.assertTrue(
                result["exact"] and result["peak_ok"] and result["kernel_ok"]
            )
            self.assertEqual(result["modes"]["checkpoint"]["wins"], 24)
            self.assertAlmostEqual(
                result["modes"]["plain"]["median_ms"]["backward_ms"][arm], 0.75
            )

    def test_paired_rounds_before_median(self):
        row = example()
        arm = gate.ARMS[-1]
        # Three equally frequent patterns. Both marginal medians save zero,
        # but two patterns have positive savings in one mode.
        for i in range(28):
            for k in range(3):
                m = row["cases"][k]["pairs"][i]["measurements"][arm]
                if i < 4 or k == 1:
                    m.update(forward_ms=10.0, total_ms=10.0 + m["backward_ms"])
                elif k == 0:
                    f = 0.5 if i % 3 == 0 else 1.0
                    m.update(forward_ms=f, total_ms=f)
                else:
                    b = 1.25 if i % 3 == 1 else 1.75
                    m.update(forward_ms=1.0, backward_ms=b, total_ms=1.0 + b)
        record = refresh(row)[arm]
        self.assertEqual(record["projected"]["wins"], 16)
        self.assertEqual(record["projected"]["median_ms_saved"], 52)
        self.assertTrue(record["eligible"])
        for mode in ("no_grad", "checkpoint"):
            self.assertEqual(record["modes"][mode]["median_paired_saved_ms"], 0)
            self.assertEqual(record["modes"][mode]["wins"], 8)

    def test_failed_sweep_forbids_any_timing_or_assembly(self):
        row = example()
        row["sweeps"]["unit"]["da"] = 1
        with self.assertRaises(ValueError):
            gate.validate(row)
        row.update(kernels={}, cases=[], summary=None)
        self.assertIs(gate.validate(row), row)
        for bad in (0, False, 0.1, -1, 65281):
            row["sweeps"]["unit"]["da"] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                gate.validate(row)

    def test_preserve_measured_rejections(self):
        arm = gate.ARMS[-1]
        for mode in ("plain", "no_grad"):
            for key in ("ptx_wgmma", "sass_hgmma", "spills", "local_ops"):
                row = example()
                row["kernels"][arm][mode][key] = 0 if key.endswith("mma") else 1
                result = refresh(row)
                self.assertFalse(result[arm]["eligible"] or result[arm]["kernel_ok"])
                self.assertTrue(result[gate.ARMS[2]]["eligible"])
        row = example()
        row["cases"][2]["pairs"][0]["measurements"][arm]["mismatches"]["dw"] = 1
        result = refresh(row)[arm]
        self.assertFalse(result["eligible"] or result["exact"])
        self.assertEqual(result["modes"]["checkpoint"]["mismatches"], 1)
        row = example()
        row["cases"][1]["pairs"][-1]["measurements"][arm]["extra_peak_mib"] = 769.0
        result = refresh(row)[arm]
        self.assertFalse(result["eligible"] or result["peak_ok"])

    def test_invalid_or_modified_evidence(self):
        good = example()
        arm = gate.ARMS[-1]
        for change in (
            lambda r, p, m, k: r.update(seed=0),
            lambda r, p, m, k: r["sweeps"]["varying"].update(extra=0),
            lambda r, p, m, k: r["cases"].reverse(),
            lambda r, p, m, k: r["cases"][1]["pairs"].pop(),
            lambda r, p, m, k: r["cases"][0]["pairs"][0]["measurements"][arm].update(
                backward_ms=0.001
            ),
            lambda r, p, m, k: r["summary"][arm].update(eligible=1),
            lambda r, p, m, k: r["summary"][arm]["projected"].update(wins=0),
            lambda r, p, m, k: r["summary"][arm]["modes"]["checkpoint"].update(
                mismatches=1
            ),
            lambda r, p, m, k: r.update(raw="private"),
            lambda r, p, m, k: p["order"].reverse(),
            lambda r, p, m, k: p.update(warmup=True),
            lambda r, p, m, k: p.update(rng_equal=False),
            lambda r, p, m, k: p.update(inputs_unchanged=1),
            lambda r, p, m, k: p["measurements"].pop("native"),
            lambda r, p, m, k: p["measurements"]["native"]["mismatches"].update(y=1),
            lambda r, p, m, k: m.update(total_ms=0.25),
            lambda r, p, m, k: m.update(forward_ms=True),
            lambda r, p, m, k: m.update(backward_ms=float("nan")),
            lambda r, p, m, k: m.update(extra_peak_mib=float("inf")),
            lambda r, p, m, k: m["mismatches"].update(y=-1),
            lambda r, p, m, k: m["mismatches"].update(do=768 * 768 * 128 + 1),
            lambda r, p, m, k: m["mismatches"].update(dw=128**2 + 1),
            lambda r, p, m, k: m["mismatches"].update(dx=False),
            lambda r, p, m, k: k.update(registers=256),
            lambda r, p, m, k: k.update(spills=-1),
            lambda r, p, m, k: k.update(ptx_wgmma=8.0),
            lambda r, p, m, k: k.update(local_ops=False),
            lambda r, p, m, k: k.update(shared_bytes=228 * 1024 + 1),
            lambda r, p, m, k: k.update(extra="private"),
        ):
            row = deepcopy(good)
            pair = row["cases"][2]["pairs"][4]
            change(row, pair, pair["measurements"][arm], row["kernels"][arm]["plain"])
            with (
                self.subTest(line=change.__code__.co_firstlineno),
                self.assertRaises(ValueError),
            ):
                gate.validate(row)


if __name__ == "__main__":
    unittest.main()
