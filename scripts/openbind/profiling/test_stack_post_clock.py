"""Archived post-rollout clocks and a synthetic, staged 8-rank prefix."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import aux_queue_clock as queue
from scripts.openbind.profiling import stack_post_clock as post
from scripts.openbind.profiling import test_phase_probe as fixture
from scripts.openbind.profiling.test_aux_queue_clock import BASE, example


def run_reader(root, code):
    return subprocess.run(
        [sys.executable, "-BS", "-"],
        input=code,
        text=True,
        capture_output=True,
        cwd=root,
        env={"PYTHONPATH": "candidate/src"},
    )


class PostClock(unittest.TestCase):
    def test_published(self):
        source = post.ROOT / "stack-compile-768-post-clock.json"
        raw = source.read_text()
        command = [sys.executable, "-BS", "-m", post.__name__]

        def read(action):
            return subprocess.check_output([*command, action], text=True, input=raw)

        self.assertEqual(read("--check"), raw)
        report = read("--report")
        self.assertEqual(report, source.with_suffix(".md").read_text())
        self.assertIn("200.49 ms between current-stream events", report)
        self.assertIn("| host | 40% | 119.41 | 117.24 | 2/24 |", report)
        self.assertIn("| stream | 40% | 118.69 | 116.52 | 2/24 |", report)
        self.assertIn("idle time", report)
        self.assertEqual(read("--emit"), post.emit() + "\n")

    def test_altered_data(self):
        old = post.reference()
        receipt = json.loads(
            (post.ROOT / "stack-compile-768-post-clock.json").read_bytes()
        )
        for edit in (
            lambda x: x.update(job=9576),
            lambda x: x["steps"].pop(),
            lambda x: x["steps"].reverse(),
            lambda x: x["steps"][0].update(start_ns=BASE),
            lambda x: x["steps"][2]["post_event_ms"].pop(),
            lambda x: x["steps"][0]["host_offset_ns"].__setitem__(3, False),
            lambda x: x["steps"][0]["stream_offset_ns"].__setitem__(7, -200),
        ):
            bad = deepcopy(receipt)
            edit(bad)
            del bad["receipt_sha256"]
            bad["receipt_sha256"] = post.digest(bad)
            # Exercise structural and arrival checks independently of the pin.
            with (
                patch.object(post, "RELEASE", bad["receipt_sha256"]),
                self.assertRaises(ValueError),
            ):
                post.validate(bad, old)
        del receipt["receipt_sha256"]
        receipt["steps"][0]["post_event_ms"][1] += 1
        receipt["receipt_sha256"] = post.digest(receipt)
        with self.assertRaises(ValueError):
            post.validate(receipt, old)

    def test_different_clocks_and_rank_changes(self):
        records = [example(r) for r in range(8)]
        for r, record in enumerate(records):
            for span in record["spans"]:
                if span["label"] == "post_rollout":
                    host = 160 if r == 7 else 20
                    span["host_ns"][1] = span["host_ns"][0] + host * 1_000_000
                    span["cuda_ms"][1] = span["cuda_ms"][0] + (100 if r == 6 else host)
        old = queue.summarize(records)
        with patch.object(post, "PROOF", post.digest(old)):
            data = post.collect(records, old, queue)
            rows = data["steps"]
            with patch.object(post, "RELEASE", data["receipt_sha256"]):
                post.validate(data, old)
            self.assertEqual(post.sensitivity(rows, old, "host", 100), (160, 36, 24))
            self.assertEqual(post.sensitivity(rows, old, "stream", 100), (100, 78, 24))
            self.assertEqual(post.sensitivity(rows, old, "stream", 20), (20, 20, 0))
            for key in ("cap_ms", "pre_post_cap_ms"):
                bad = deepcopy(old)
                bad["steps"][0][key][0] += 1
                with (
                    patch.object(post, "PROOF", post.digest(bad)),
                    self.assertRaises(ValueError),
                ):
                    post.collect(records, bad, queue)

    def test_staged_reader(self):
        class Stage(fixture.AuxiliaryProbeTest):
            pass

        self.addCleanup(Stage.doClassCleanups)
        Stage.setUpClass()
        root, attempt = Stage.root, Stage.attempt
        run = Stage.run_dir.rename(Stage.run_dir.with_name("compare-turbo-768-9575"))
        (attempt / "run").write_text(str(run))
        (attempt / "id").write_text("9575")
        (root / "submission/ids").write_text("candidate candidate-phases 9575")
        (attempt / "partial-verified").touch()
        fixture.write(
            attempt / "prefix.json", dict(first=201, last=244, ranks=8, matched=352)
        )
        for path in Stage.obs.glob("gpu-*.json"):
            fixture.write(path, json.loads(path.read_bytes()) | dict(job="9575"))
        proof = json.loads(
            run_reader(
                root,
                "import json, pathlib\n"
                "from scripts.openbind.profiling import aux_queue_clock as a\n"
                "print(json.dumps(a.extract(pathlib.Path.cwd(),9575)))",
            ).stdout
        )
        with patch.object(post, "PROOF", post.digest(proof)):
            data = post.collect([example(r) for r in range(8)], proof, queue)
            with patch.object(post, "RELEASE", data["receipt_sha256"]):
                script = post.emit()
                result = run_reader(root, script)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), post.validate(data, proof))
        for value in (str(root), str(BASE), "cuda_ms", "host_ns", "draw"):
            self.assertNotIn(value, result.stdout)
        (attempt / "partial-verified").unlink()
        bad = run_reader(root, script)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
        self.assertNotIn(str(root), bad.stderr)
