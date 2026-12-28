"""A five-seed evaluation belongs to one suite and leaves its screen intact."""

import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from urllib.parse import unquote

from scripts.openbind.profiling import dashboard, extend_seeds, suite


class DashboardSeedsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "Study #1" / "test & control"
        self.extension = self.run.with_name(self.run.name + "-seeds.json")
        self.report = self.run / "comparison.json"
        plan = dict(
            case="suite",
            reference="abc",
            name="prefetch-8",
            matched_screen=True,
            candidate_backend="cueq",
            turbo_runtime=8399,
            arms=["native", "cueq", "candidate"],
            crop=384,
            pairs=1,
            seeds=[0],
        )
        timing = {
            arm: [
                dict(
                    checkpoint=str(i) * 64,
                    loss=[1] * 200,
                    max_loss_delta=0,
                    seconds=3,
                    peak=40,
                )
            ]
            for i, arm in enumerate(plan["arms"])
        }
        scores = []
        for seed, delta in enumerate([0.01, 0, 0.02, -0.03, -0.05]):
            for arm, score in (
                ("native", 0.5),
                ("cueq", 0.6),
                ("candidate", 0.6 + delta),
            ):
                row = dict(
                    arm=arm,
                    seed=seed,
                    checkpoint=timing[arm][0]["checkpoint"],
                    weights={"gdt_ts": 1},
                    dataset="fixture",
                    torch="test",
                    targets={t: dict(gdt_ts=score, rmsd=1) for t in suite.PANEL},
                )
                if seed:
                    scores.append(row)
                else:
                    path = self.run / "quality" / arm / "0"
                    path.mkdir(parents=True)
                    (path / "scores.json").write_text(json.dumps(row))
        (self.run / "plan.json").write_text(json.dumps(plan))
        (self.run / "comparison.html").write_text("original")
        report = dict(
            plan=plan, timings=timing, quality=suite.quality(self.run, plan, timing)
        )
        self.report.write_text(json.dumps(report))
        self.payload = extend_seeds.analyze(
            self.run, dict(source=extend_seeds.sha(self.report), scores=scores, job=17)
        )

    def publish(self):
        self.extension.write_text(json.dumps(self.payload))

    def test_original_result_and_archive(self):
        before = dashboard.record(self.root, self.report)
        self.assertNotIn("seed_extension", before)
        self.publish()
        current = dashboard.record(self.root, self.report)
        extra = current.pop("seed_extension")
        self.assertEqual(current, before)
        self.assertEqual(current["plan"]["seeds"], [0])
        self.assertIn("--seeds 1 ", current["command"])
        self.assertAlmostEqual(current["quality"]["selection"]["candidate"], 0.61)
        self.assertEqual(extra["targets"], 4)
        self.assertEqual(extra["backend"], "cueq")
        self.assertEqual([x["seed"] for x in extra["per_seed"]], list(range(5)))
        self.assertAlmostEqual(extra["per_seed"][0]["delta"], 0.01)
        self.assertAlmostEqual(extra["mean"]["delta"], -0.01)
        self.assertAlmostEqual(extra["mean"]["candidate"], 0.59)
        self.assertIn("%23", extra["url"])
        self.assertNotIn("scores", extra)
        (self.root / "unrelated-seeds.json").write_text("private")
        path = dashboard.build(self.root, archive=self.root / "portable.zip")
        with zipfile.ZipFile(path) as archive:
            self.assertNotIn("unrelated-seeds.json", archive.namelist())
            self.assertEqual(
                archive.read(unquote(extra["url"])), self.extension.read_bytes()
            )
            self.assertIn(extra["url"].encode(), archive.read("dashboard.html"))
        self.assertEqual(self.payload["source"], extend_seeds.sha(self.report))
        self.assertFalse((self.run / "quality/candidate/1").exists())

    def test_reject_tampered_extension(self):
        for field, key, val in (
            ("scores", "checkpoint", "different"),
            ("scores", "dataset", "different"),
            ("per_seed", "delta", 0.5),
            ("scores", "targets", {}),
        ):
            with self.subTest(key=key):
                self.publish()
                payload = extend_seeds.read(self.extension)
                payload[field][0][key] = val
                self.extension.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
                    dashboard.record(self.root, self.report)
        for change in (dict(source="wrong"), dict(scores=[]), dict(delta=0)):
            with self.subTest(keys=change.keys()):
                self.extension.write_text(json.dumps(dict(self.payload, **change)))
                with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
                    dashboard.record(self.root, self.report)

    def test_reject_changed_original(self):
        self.publish()
        original = self.report.read_bytes()
        self.report.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
            dashboard.record(self.root, self.report)
        self.report.write_bytes(original)
        score = self.run / "quality/candidate/0/scores.json"
        changed = extend_seeds.read(score)
        next(iter(changed["targets"].values()))["gdt_ts"] = 0.4
        score.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
            dashboard.record(self.root, self.report)

    def test_reject_symlink(self):
        other = self.root / "other.json"
        other.write_text(json.dumps(self.payload))
        self.extension.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "Unsafe evaluation"):
            dashboard.record(self.root, self.report)

    @unittest.skipUnless(shutil.which("node"), "Node needed to render the template")
    def test_quality_tab(self):
        self.publish()
        html = dashboard.build(self.root).read_text()
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        # Replace only the initial render so the test needs no canvas or browser.
        harness = """
const elements = {}, window = {};
const document = { getElementById(id) { return elements[id] ??= {value: ""}; } };
"""
        render = """
tab = 2;
render();
const quality = $("body").innerHTML;
$("swap").onclick();
const swapped = $("body").innerHTML;
tab = 5;
render();
console.log(JSON.stringify([
    quality, swapped, $("summary").innerHTML, $("body").innerHTML
]));
"""
        proc = subprocess.run(
            ["node", "-"],
            input=harness + script.rsplit("render();", 1)[0] + render,
            capture_output=True,
            text=True,
            check=True,
        )
        quality, swapped, summary, replay = json.loads(proc.stdout)
        for view in (quality, swapped):
            self.assertIn("1 seed(s) for A", view)
            self.assertEqual(view.count("data-seed-extension"), 1)
            self.assertIn("prefetch-8 minus cuEq", view)
            self.assertIn("same round-1 EMA checkpoints and 4 targets", view)
            self.assertIn("test &amp; control", view)
            self.assertIn("Arithmetic mean", view)
            self.assertIn("-0.010000", view)
            self.assertIn("-0.050000", view)
        self.assertIn("--seeds 1 ", replay)
        self.assertNotIn("data-seed-extension", replay + summary)
        self.assertNotIn("-seeds.json", replay + summary)


if __name__ == "__main__":
    unittest.main()
