"""Check pooled cap readings independently of the per-rank curves."""

import csv
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.openbind.profiling import dashboard, observations
from scripts.openbind.profiling.test_observations import fixture


def sensor(arm, rank, job, capped):
    record = fixture()
    record.update(job=job, rank=rank, local=rank, device=f"gpu-{rank}")
    # Readings sit exactly on both window boundaries. Include only [41, 401).
    record["bounds"] = [[200 + i, 2 * i + 1] for i in range(201)]
    if capped:
        for row in record["samples"]:
            limit = 500 if arm == "native" and rank else 700
            cycle = [(100, 0.9), (99, 1), (100, 0.5), (80, 0.4)]
            activity, fraction = cycle[((row["t"] - 41) // 2) % 4]
            if arm == "candidate":
                activity, fraction = 99, 0.95
            if not 41 <= row["t"] < 401:
                limit, activity, fraction = 300, 100, 1
            row.update(limit_w=limit, watts=limit * fraction, gpu=activity)
    return record


class DashboardPowerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "experiment"
        self.report = self.folder / "comparison.json"
        (self.folder / "submission").mkdir(parents=True)
        (self.folder / "comparison.html").write_text("original")
        plan = dict(
            case="suite",
            reference="abc",
            name="prefetch-8",
            crop=384,
            seeds=[0],
            nodes=1,
            per_node=2,
            observe=1,
            observation_hashes=True,
        )
        timings = {
            arm: [dict(loss=[1] * 200, seconds=2, peak=8)] * 2
            for arm in ("native", "candidate")
        }
        runs = {}
        self.jobs = {}
        with (self.folder / "steps.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "arm_round",
                    "rank",
                    "node",
                    "step",
                    "phase",
                    "watts",
                    "temp",
                    "gpu",
                    "memory",
                    "used_gib",
                    "seconds",
                    "joules",
                ),
                extrasaction="ignore",
            )
            writer.writeheader()
            for arm in timings:
                for n in (1, 2):
                    key = f"{arm}-{n}"
                    job = self.jobs[key] = str(100 + len(self.jobs))
                    dest = self.folder / "observations" / key
                    dest.mkdir(parents=True)
                    runs[key] = dict(warmup=dict(joules=8000), timed=dict(joules=72000))
                    for rank in (0, 1):
                        record = sensor(arm, rank, job, capped=n == 1)
                        (dest / f"gpu-{rank:05d}.json").write_text(json.dumps(record))
                        _, steps = observations.device(record, 2)
                        for i, row in enumerate(steps, 201):
                            writer.writerow(
                                dict(
                                    arm_round=key,
                                    rank=rank,
                                    node=0,
                                    step=i,
                                    phase="warmup" if i <= 220 else "timed",
                                    **row,
                                )
                            )
        (self.folder / "submission/ids").write_text(
            "".join(f"candidate {key} {job}\n" for key, job in self.jobs.items())
        )
        self.data = dict(
            plan=plan,
            timings=timings,
            observations=dict(runs=runs),
            observation_sha256=observations.fingerprints(self.folder),
        )
        self.report.write_text(json.dumps(self.data))

    def test_timed_power_and_legacy(self):
        result = dashboard.record(self.root, self.report)
        self.assertEqual(set(result["power"]), {"native-1", "candidate-1"})
        native = result["power"]["native-1"]
        self.assertEqual((native["min_limit"], native["max_limit"]), (500, 700))
        self.assertEqual(native["samples"], 360)
        self.assertEqual(native["near_limit"], 180)
        self.assertEqual(native["full_near_limit"], 90)
        self.assertAlmostEqual(native["mean_fraction"], 0.7)
        self.assertEqual(native["p95_fraction"], 1)
        self.assertEqual(result["power"]["candidate-1"]["full_near_limit"], 0)
        self.assertEqual(len(result["series"]["native-2"]["1"]), 200)
        self.assertEqual(dashboard.power_limits(self.folder, {"plan": {}}, {}), {})

    def test_changed_or_partial_readings(self):
        path = self.folder / "observations/native-1/gpu-00001.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "Changed GPU telemetry"):
            dashboard.record(self.root, self.report)
        for update in (
            lambda r: r["samples"][40].pop("limit_w"),
            lambda r: r["samples"][-1].pop("limit_w"),
            lambda r: r["samples"][15].update(limit_w=0),
            lambda r: r["samples"][5].update(limit_w=True),
            lambda r: r.update(device="gpu-0"),
            lambda r: r.update(job="other"),
            lambda r: r.update(rank=0),
            lambda r: r["samples"][60].update(gpu=101),
            lambda r: r["bounds"].pop(),
        ):
            record = json.loads(original)
            update(record)
            path.write_text(json.dumps(record))
            self.data["observation_sha256"] = observations.fingerprints(self.folder)
            with self.assertRaises(ValueError):
                dashboard.power_limits(self.folder, self.data, self.jobs)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "coverage"):
            dashboard.power_limits(self.folder, self.data, self.jobs)

    @unittest.skipUnless(shutil.which("node"), "Node needed to render the template")
    def test_portable_infrastructure_view(self):
        path = dashboard.build(self.root, archive=self.root / "portable.zip")
        with zipfile.ZipFile(path) as archive:
            html = archive.read("dashboard.html").decode()
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        harness = """
const elements = {}, window = {};
const ctx = new Proxy({}, {get() { return () => {}; }});
const document = {getElementById(id) {return elements[id] ??= {
  value: id === "rank" ? "0" : "", style: {}, clientWidth: 500, getContext: () => ctx
};}};
"""
        render = """
tab = 3;
render();
const panel = () => $("body").innerHTML;
const first = panel();
$("rank").onchange({target: {value: "1"}});
const otherRank = panel();
$("swap").onclick();
const swapped = panel();
selected = [[0, "native", 2], [0, "candidate", 1]];
render();
const mixed = panel();
selected[1][2] = 2;
render();
console.log(JSON.stringify([first, otherRank, swapped, mixed, panel()]));
"""
        proc = subprocess.run(
            ["node", "-"],
            input=harness + script.rsplit("render();", 1)[0] + render,
            capture_output=True,
            text=True,
            check=True,
        )
        first, other_rank, swapped, mixed, legacy = json.loads(proc.stdout)
        self.assertIn("A · Native", first)
        self.assertIn("500–700 W", first)
        self.assertIn("70.00%", first)
        self.assertIn("90 / 360 (25.00%)", first)
        self.assertIn("0 / 360 (0.00%)", first)
        self.assertIn("all timed readings across all ranks", first)
        self.assertEqual(
            first.split("</section>")[0], other_rank.split("</section>")[0]
        )
        self.assertIn("B · Native", swapped)
        self.assertLess(swapped.index("0 / 360"), swapped.index("90 / 360"))
        self.assertIn("No power limit recorded", mixed)
        self.assertNotIn("90 / 360", mixed)
        self.assertNotIn("data-power-summary", legacy)
        self.assertIn('id="line"', legacy)
