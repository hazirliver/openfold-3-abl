"""Validate release profiles against independently exported measurements."""

import json
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"


class GPUProfiles(unittest.TestCase):
    def test_activity(self):
        seen = 0
        for p in (ROOT / "exports/gpu").glob("S*.json"):
            d = json.loads(p.read_text())
            original = json.loads((p.parent.parent / p.name).read_text())
            for step, w in d.items():
                seen += 1
                raw = original["windows"][step]
                for j, k in [(1, "kernel"), (2, "nccl")]:
                    self.assertEqual(
                        sum(b[j] for b in w["bins"]),
                        round(raw["activity"][k]["busy_ms"] * 1e6),
                    )
                self.assertEqual(len(set(a[0] for a in w["launch"])), len(w["launch"]))
                for _, idx, _, _, n in w["launch"]:
                    self.assertGreaterEqual(w["stacks"][idx][1], n)
        self.assertEqual(seen, 34)

    def test_profiles(self):
        with ZipFile(ROOT / "visuals/GPU-flamegraphs.zip") as z:
            for p in (ROOT / "exports/gpu").glob("*.json"):
                profile = json.loads(z.read(p.stem + ".speedscope.json"))
                labels = [s["name"] for s in profile["shared"]["frames"]]
                s = profile["profiles"][0]
                self.assertEqual(s["unit"], "nanoseconds")
                self.assertEqual(sum(s["weights"]), s["endValue"])
                paths = [tuple(labels[i] for i in stack) for stack in s["samples"]]
                self.assertEqual(len(paths), len(set(paths)))
                tree = set(paths)
                self.assertFalse(
                    any(path[:i] in tree for path in paths for i in range(1, len(path)))
                )
                if p.stem == "T01":
                    self.assertTrue(
                        any(
                            path[0].startswith("OF3 ")
                            and any(f.startswith("aten::") for f in path)
                            for path in paths
                        )
                    )
