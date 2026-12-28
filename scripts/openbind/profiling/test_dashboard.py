"""Dashboard integrity, portability and private retrieval checks."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import dashboard, raw_profiles


class DashboardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "tmp suite #1"
        self.run.mkdir()
        self.plan = dict(
            case="suite",
            reference="abcd",
            seeds=[0],
            nodes=2,
            per_node=8,
            profiles=[1],
            changes={},
            screen=True,
        )
        (self.run / "comparison.html").write_text("report")
        (self.run / "comparison.json").write_text(
            json.dumps(
                dict(
                    plan=self.plan,
                    timings={"native": [{"loss": ["</script>"]}], "candidate": [{}]},
                )
            )
        )
        (self.run / "cluster-id").write_text("repeat-12345678")
        obs = self.run / "observations"
        obs.mkdir()
        (obs / "native-profile.json").write_text(
            json.dumps(dict(job="42", traces=[{"rank": 0}]))
        )

    def test_links_and_archive(self):
        raw = self.run / "raw"
        raw.mkdir()
        (raw / "native-rank-0.nsys-rep").write_bytes(b"private")
        digest = hashlib.sha256(b"private").hexdigest()
        (raw / "native-rank-0.nsys-rep.sha256").write_text(
            digest + "  native-rank-0.nsys-rep\n"
        )
        (self.run / "private-notes.csv").write_text("unrelated")
        target = dashboard.build(self.root)
        text = target.read_text()
        self.assertIn("tmp%20suite%20%231/raw/native-rank-0.nsys-rep", text)
        self.assertNotIn('["</script>"]', text)
        self.assertIn("--profile", text)
        self.assertIn("WORKERS", text)
        self.assertEqual(dashboard.build(self.root).read_text(), text)
        out = dashboard.build(self.root, archive=self.root / "results.zip")
        with zipfile.ZipFile(out) as archive:
            self.assertNotIn(b"raw/native-rank", archive.read("dashboard.html"))
            self.assertFalse(
                any(n.endswith("private-notes.csv") for n in archive.namelist())
            )
            self.assertIn(self.run.name + "/cluster-id", archive.namelist())
            self.assertFalse(any("/raw/" in n for n in archive.namelist()))
            self.assertIn(self.run.name + "/comparison.json", archive.namelist())
        self.assertEqual(target.read_text(), text)

    def test_telemetry_grid(self):
        plan = {"per_node": 1, "nodes": 1}
        observations = {
            "native-1": {"warmup": {"joules": 20}, "timed": {"joules": 180}}
        }
        header = (
            "arm_round,rank,node,step,phase,watts,temp,"
            "gpu,memory,used_gib,seconds,joules\n"
        )
        rows = [
            f"native-1,0,0,{i},{'warmup' if i <= 220 else 'timed'},100,40,20,30,3,1,1\n"
            for i in range(201, 401)
        ]
        path = self.run / "steps.csv"
        path.write_text(header + "".join(rows))
        self.assertEqual(
            len(dashboard.step_series(self.run, plan, observations)["native-1"]["0"]),
            200,
        )
        for broken in [
            rows[:-1],
            rows[::-1],
            rows[:1] + rows,
            [rows[0].replace(",100,", ",nan,"), *rows[1:]],
        ]:
            path.write_text(header + "".join(broken))
            with self.assertRaises(ValueError):
                dashboard.step_series(self.run, plan, observations)

    def test_guard_existing_page(self):
        (self.root / "dashboard.html").write_text("my unrelated page")
        with self.assertRaises(ValueError):
            dashboard.build(self.root)

    def test_wrong_trace(self):
        f = self.run / "view.json"
        f.write_text(
            json.dumps(
                {"233": {"wall": 1000000, "bins": [[500]], "stacks": [[[], 1000]]}}
            )
        )
        trace = {
            "windows": {"233": dict(wall_ms=1, gpu_busy_ms=0.0005, gpu_work_ms=0.001)}
        }
        dashboard.view(f, trace)
        trace["windows"]["233"]["gpu_busy_ms"] = 0.01
        with self.assertRaisesRegex(ValueError, "gpu_busy_ms"):
            dashboard.view(f, trace)

    @patch("scripts.openbind.profiling.raw_profiles.subprocess.run")
    def test_raw_transfer(self, run):
        content = b"trace bytes"

        def ssh(command, stdout, check):
            self.assertTrue(check)
            self.assertIn("repeat-12345678", command[-1])
            self.assertIn("== 42", command[-1])
            stdout.write(
                hashlib.sha256(content).hexdigest().encode()
                if "sha256sum" in command[-1]
                else content
            )

        run.side_effect = ssh
        raw_profiles.download(self.run, "host", "/stage")
        self.assertEqual(run.call_count, 4)
        raw_profiles.download(self.run, "host", "/stage")
        self.assertEqual(run.call_count, 6)
        file = self.run / "raw/native-rank-0.sqlite"
        self.assertEqual(file.read_bytes(), content)
        file.write_bytes(b"truncated")
        raw_profiles.download(self.run, "host", "/stage")
        self.assertEqual(file.read_bytes(), content)
        self.assertEqual(run.call_count, 9)
        (self.run / "cluster-id").write_text("../untrusted")
        with self.assertRaises(ValueError):
            raw_profiles.download(self.run, "host", "/stage")
