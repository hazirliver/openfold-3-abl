"""Rank-local phase measurements with deliberately unrelated clock origins."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling import graph_peers as peers


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(root):
    plan = dict(
        case="candidate-nsys",
        jobs=[["candidate", "candidate-nsys", "nsys"]],
        backend="cueq",
        candidate_backend="cueq",
        experiment="graph-loop",
        reference=rerun.BASE,
        candidate_head=rerun.BASE,
        crop=384,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        shared_readinto=True,
        reader_sha256=rerun.READER_SHA256,
        shared_prefetch=8,
        loader_sha256=rerun.READER_LOADERS[8],
        expected_calls=[graph_depth.CLIP, graph_depth.GRAPH],
        manifests={"candidate/core": graph_depth.CORE["baseline"]},
        graph_probe_reference=rerun.GRAPH_PROBE_REFERENCE,
        cuda_graph_trace="node",
        rank=0,
        first=233,
        last=237,
        stop=244,
    )
    (root / "plan.json").write_text(json.dumps(plan))
    attempt = root / "candidate/PRIVATE"
    attempt.mkdir(parents=True)
    run = attempt.parent / "runs/compare-cueq-384-100"
    clean = root / Path(rerun.GRAPH_PROBE_REFERENCE).name
    for folder in (run, clean):
        (folder / "metrics").mkdir(parents=True)
    (attempt / "id").write_text("100")
    (attempt / "run").write_text(str(run))
    (attempt / "config").write_text("cueq 384 nsys 232 238 244 0")
    (attempt / "partial-verified").touch()
    (attempt / "prefix.json").write_text(
        json.dumps(dict(first=201, last=244, ranks=8, matched=352))
    )
    nvtx = []
    for r in range(8):
        path = attempt / f"rank-{r}"
        path.mkdir()
        metrics = [dict(event="start", rank=r, world_size=8, step=200)]
        for s in range(201, 401):
            sample = dict(
                batch_idx=s - 201,
                recycles=s % 4,
                pdb_id=["PRIVATE"],
                preferred_chain_or_interface=["PRIVATE"],
                tokens=384,
                valid_tokens=380,
                crop_sha256="a" * 64,
            )
            metrics.append(
                dict(
                    event="update",
                    rank=r,
                    step=s,
                    seconds=1.0,
                    finite=True,
                    lr=1e-3,
                    microbatches=[sample],
                )
            )
        name = f"rank-{r:05d}.jsonl"
        write(run / "metrics" / (name + ".partial"), metrics[:45])
        write(
            clean / "metrics" / name,
            [metrics[0], *(dict(m, seconds=0.9) for m in metrics[1:])],
        )
        zero = 99_000_000_000 * (r + 1)
        rows = [dict(phase="boundary", rank=r, step=232, time=zero - 1)]
        for s in range(233, 239):
            base = zero + (s - 233) * 10**9

            def marker(label, start, end, base=base, s=s, r=r, rows=rows):
                a, b = base + start * 10**6, base + end * 10**6
                rows.append(dict(phase=label, rank=r, step=s, start=a, end=b))
                if r == 0:
                    nvtx.append(
                        (a - 10**10, b - 10**10 + 2000, f"u{s}/r0/c0/grad/{label}")
                    )

            marker("ema", 0, 10)
            if s == 238:
                break
            for j in range(s % 4 + 1):
                marker("template", 50 + j, 51 + j)
            marker("wait", 10, 30)
            extra = (r if s % 2 else 8 - r) if r else 10
            marker("run_trunk", 40, 100 + extra)
            marker("_rollout", 130, 200 + r)
            marker("_train_diffusion", 220, 320)
            marker("loss", 330, 360)
            marker("backward", 380, 600 + r)
            marker("clip_and_accumulate", 600 + r, 630 + r)
            marker("_sync_and_average_grads", 640 + r, 900)
            # This unrelated collective must not affect the first SUM.
            marker("reduce", 608, 609)
            for dt in (650 + r, 685, 690):
                marker("reduce", dt, dt + 1)
            marker("adam", 920, 970)
            rows.append(dict(phase="boundary", rank=r, step=s, time=base + 10**9 - 1))
        write(path / "trainer.jsonl", rows)
    with closing(sqlite3.connect(attempt / "rank-0/window.sqlite")) as db:
        db.execute("CREATE TABLE NVTX_EVENTS(start,end,text)")
        db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?)", nvtx)
        db.commit()
    return attempt, clean


class TestGraphPeers(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.attempt, self.clean = fixture(self.root)

    def test_local_durations_and_complete_window(self):
        report = peers.extract(self.attempt, self.clean)
        self.assertEqual(report["reference_job"], 9174)
        self.assertEqual(report["max_nvtx_delta_ms"], 0.002)
        self.assertEqual([row["recycles"] for row in report["steps"]], [1, 2, 3, 0, 1])
        first = report["steps"][0]["ms"]
        self.assertEqual(
            first["run_trunk"], dict(rank0=70, peer_median=64, peer_max=67)
        )
        self.assertEqual(first["backward"]["peer_median"], 224)
        self.assertEqual(first["_rollout"]["peer_max"], 77)
        self.assertEqual(first["to_first_reduce"]["peer_max"], 657)
        self.assertEqual(first["first_reduce"]["peer_max"], 1)
        self.assertEqual(first["first_to_second_reduce"]["peer_max"], 34)
        sums = report["totals_ms"]
        self.assertEqual(sums["wall"]["rank0"], 5000)
        self.assertEqual(sums["clean_callback"]["rank0"], 4500)
        self.assertEqual(sums["run_trunk"]["peer_max"], 323)
        self.assertNotIn("clean_callback", peers.extract(self.attempt)["totals_ms"])
        self.assertNotIn("PRIVATE", json.dumps(report))

    def test_invalid_inputs(self):
        for path, before, after in (
            (self.attempt / "config", "nsys", "markers"),
            (self.attempt / "prefix.json", "352", "351"),
            (self.attempt / "rank-7/trainer.jsonl", '"rank": 7', '"rank": 6'),
            (self.attempt / "rank-2/trainer.jsonl", '"template"', '"missing"'),
            (self.attempt / "rank-2/trainer.jsonl", '"reduce"', '"other"'),
            (self.clean / "metrics/rank-00007.jsonl", '"recycles": 1', '"recycles": 2'),
            (self.clean / "metrics/rank-00001.jsonl", '"tokens": 384', '"tokens": 768'),
            (self.clean / "metrics/rank-00002.jsonl", '"PRIVATE"', '"mismatch"'),
        ):
            text = path.read_text()
            path.write_text(text.replace(before, after))
            with self.subTest(before=before), self.assertRaises(ValueError):
                peers.extract(self.attempt, self.clean)
            path.write_text(text)
        with closing(sqlite3.connect(self.attempt / "rank-0/window.sqlite")) as db:
            db.execute("UPDATE NVTX_EVENTS SET end=end+20000000")
            db.commit()
        with self.assertRaises(ValueError):
            peers.extract(self.attempt)

    def test_stdin(self):
        def run():
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    "-",
                    str(self.attempt),
                    "--clean",
                    str(self.clean),
                ],
                input=Path(peers.__file__).read_bytes(),
                capture_output=True,
                cwd=self.root,
                env={"PYTHONPATH": str(Path(peers.__file__).resolve().parents[3])},
                check=False,
            )

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout), peers.extract(self.attempt, self.clean)
        )
        (self.attempt / "rank-4/trainer.jsonl").unlink()
        result = run()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn(b"PRIVATE", result.stderr)
        self.assertNotIn(str(self.root).encode(), result.stderr)


if __name__ == "__main__":
    unittest.main()
