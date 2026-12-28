"""Offline coverage, pairing, latest-rank switching and output safety."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean

if __package__:
    from scripts.openbind.profiling import hopper_interval as interval
else:
    import hopper_interval as interval

ARCHIVE = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
)
FILES = [
    ARCHIVE / f"{name}.json"
    for name in ("prefetch-8-ipc", "pack-perms-ipc", "prefetch-8-markers")
]


def marker(kind):
    groups = [1, 127, 128, 255, 256, 349, 350, 384]
    summary = dict(
        depth=8,
        crop=384,
        world_size=8,
        timed_updates=180,
        checked_updates=200,
        matched_samples=1600,
        finite=True,
        valid_tokens=320000,
        private="private-host",
    )
    timeline = {}
    calls = []
    for step in range(221, 401):
        rows = []
        for rank in range(8):
            arrival = 202 if rank == 7 else 200 if rank == 6 else 150
            gap = 21 if rank == 7 else 1
            row = dict(
                rank=rank,
                cycles=step % 4 + 1,
                _rollout=[1, 10],
                _train_diffusion=[10 + gap, 80],
                unknown=gap + 2,
                arrival=arrival,
                end=240,
                reduce=[[arrival, 205], [206, 208], [209, 210]],
            )
            if kind != "markers":
                calls.append(66 if kind == "packed" else 65 + groups[rank])
                row["ipc"] = dict(detach_calls=calls[-1])
            rows.append(row)
        timeline[str(step)] = dict(late=7, skew=52, ranks=rows)
    if calls:
        summary["handoff"] = dict(
            all=dict(detach_calls=dict(count=len(calls), mean=fmean(calls)))
        )
    return dict(summary=summary, timeline=timeline)


class IntervalTest(unittest.TestCase):
    def test_latest_rank_switch_and_inclusive_bins(self):
        text = interval.render(marker("stock"), marker("packed"), marker("markers"))
        # The last arrival switches to rank 6 after shortening the intervals.
        self.assertIn(
            "| Stock IPC | 3.50 | 1.00 | 21.00 | 21.00 | 21.00 | 21.00 | 2.25 | 2.50 |",
            text,
        )
        for label in ("1–127", "128–255", "256–349", "350–384"):
            self.assertIn(f"| {label} | 360 |", text)
        self.assertIn("350–384 | 360 | 11.00 | 11.00 | 11.00", text)
        self.assertNotIn("private", text)

    def test_pair_mismatches(self):
        stock = marker("stock")
        packed = marker("packed")
        for first, second in (
            (stock, stock),
            (packed, stock),
            (marker("markers"), packed),
        ):
            with self.assertRaises(ValueError):
                interval.render(first, second)
        for field, value in (
            ("depth", 12),
            ("crop", 640),
            ("matched_samples", 0),
            ("finite", False),
            ("valid_tokens", 320001),
            ("input_hashes", {"private": "private"}),
        ):
            other = marker("markers")
            other["summary"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                interval.render(stock, packed, other)
        other = marker("markers")
        for r in other["timeline"]["400"]["ranks"]:
            r["cycles"] = 2
        with self.assertRaises(ValueError):
            interval.render(stock, packed, other)

    def test_bad_timeline(self):
        packed = marker("packed")
        for change in (
            lambda t, s, r: t.pop("399"),
            lambda t, s, r: s["ranks"].reverse(),
            lambda t, s, r: s.update(late=6),
            lambda t, s, r: r.update(cycles=3),
            lambda t, s, r: r.update(arrival=1),
            lambda t, s, r: r.update(_rollout=[0, float("nan")]),
            lambda t, s, r: r.update(_train_diffusion=[5, 12]),
            lambda t, s, r: r.update(unknown=0),
            lambda t, s, r: r.pop("ipc"),
            lambda t, s, r: r["ipc"].update(detach_calls=800),
        ):
            stock = marker("stock")
            t = stock["timeline"]
            s = t["221"]
            change(t, s, s["ranks"][0])
            with self.assertRaises(ValueError):
                interval.render(stock, packed)

    def test_stdin_free_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"private-{k}.json" for k in ("stock", "packed")]
            for path, data in zip(
                paths, (marker("stock"), marker("packed")), strict=True
            ):
                path.write_text(json.dumps(data))
            cmd = [sys.executable, "-B", interval.__file__, *paths]
            good = subprocess.run(cmd, text=True, capture_output=True, check=True)
            self.assertIn("| Packed IPC |", good.stdout)
            self.assertNotIn("private", good.stdout + good.stderr)
            paths[1].write_text("private broken data")
            bad = subprocess.run(cmd, text=True, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(bad.stdout)
            self.assertNotIn("private", bad.stderr)

    @unittest.skipUnless(all(p.exists() for p in FILES), "Archived exports absent")
    def test_existing_exports(self):
        text = interval.render(*(json.loads(p.read_bytes()) for p in FILES))
        self.assertIn("Stock IPC | 134.78", text)
        self.assertIn("Packed IPC | 132.88", text)
        self.assertIn("166.07", text)
        self.assertIn("350–384 | 764 | 147.21", text)
        self.assertIn("1–127 | 81 | 42.45", text)


if __name__ == "__main__":
    unittest.main()
