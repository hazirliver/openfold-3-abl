"""Exercise the complete CPU report with synthetic rank logs and evaluator outputs."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from scripts.openbind.profiling import suite, training


class SuiteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(
            pairs=1,
            candidate_backend="native",
            crop=384,
            reference="test",
            seeds=[0, 1],
        )
        self.make_runs(suite.ARMS)

    def make_runs(self, arms):
        for arm in arms:
            side = "candidate" if arm == "candidate" else "baseline"
            base = self.root / side
            d = base / arm
            (base / "plan").mkdir(parents=True, exist_ok=True)
            (base / "plan" / (arm + "-1")).write_text(str(d))
            (d / "metrics").mkdir(parents=True)
            (d / "verified").touch()
            (d / "run").write_text(str(d))
            (d / "verified.json").write_text(json.dumps({"sha256": arm}))
            (d / "runner.yaml").write_text("test")
            digest = hashlib.sha256(b"test").hexdigest()
            (d / "inputs.sha256").write_text(
                "".join(
                    f"{digest}  {name}\n"
                    for name in [
                        "runner.yaml",
                        "last.ckpt",
                        "pilot.sha256",
                        "metrics.py",
                    ]
                )
            )
            (d / "runtime-1.sha256").write_text(digest)
            calls = dict(
                _attention=1,
                _combine_projections=1,
                _cueq_triangle_mult=1,
                _cueq_triangle_attn=1,
                _triton_evo_attn=1,
            )
            if arm in ("turboatt", "turbo"):
                calls["turbo_attention"] = 1
            if arm in ("turbomul", "turbo"):
                calls["turbo_trimul"] = 1
            (d / "dispatch.json").write_text(json.dumps(calls))
            flags = {
                f"use_{name}_triangle_kernels": arm == name
                for name in ("triton", "cueq")
            }
            start = dict(
                event="start",
                world_size=8,
                step=200,
                epoch=1,
                requested_backends=flags,
                turbo_backend=arm if arm.startswith("turbo") else None,
                diffusion_samples=32,
                precision="bf16-mixed",
                matmul_precision="high",
                torch_version="test",
                device="H100",
            )
            sample = dict(
                valid_tokens=300,
                tokens=384,
                pdb_id=["x"],
                crop_sha256="test",
                preferred_chain_or_interface=["A"],
                recycles=1,
                components={"loss": 1.0},
                grad_norm=1,
            )
            updates = [
                dict(
                    event="update",
                    local_step=i,
                    step=200 + i,
                    epoch=1,
                    seconds=2,
                    lr=0.01,
                    finite=True,
                    peak_allocated_bytes=2**30,
                    loss=1,
                    microbatches=[sample],
                )
                for i in range(1, 201)
            ]
            end = dict(
                event="epoch_end",
                step=400,
                epoch=1,
                timed_updates=180,
                timed_seconds=180 if arm == "candidate" else 360,
            )
            for rank in range(8):
                rows = [
                    dict(start, device_assignment=str(rank)),
                    *updates,
                    end,
                    dict(event="end", step=400),
                ]
                (d / "metrics" / f"rank-{rank:05d}.jsonl").write_text(
                    "".join(json.dumps(dict(r, rank=rank)) + "\n" for r in rows)
                )
            for seed in self.plan["seeds"]:
                scores = self.root / "quality" / arm / str(seed)
                scores.mkdir(parents=True)
                rows = {k: dict(rmsd=2, gdt_ts=0.8) for k in suite.PANEL}
                rows["7vus"]["lddt_intra_protein"] = (
                    0.5 + seed / 10 + (0.01 if arm == "candidate" else 0)
                )
                record = dict(
                    arm=arm,
                    seed=seed,
                    checkpoint=arm,
                    targets=rows,
                    dataset="test",
                    torch="test",
                    weights={"lddt_intra_protein": 20, "rasa": 10},
                )
                (scores / "scores.json").write_text(json.dumps(record))

    def test_report(self):
        data = suite.timings(self.root, self.plan)
        self.assertEqual(data["candidate"][0]["speed"], 2)
        suite.report(self.root, self.plan, data)
        self.assertIn("pending", (self.root / "comparison.md").read_text())
        q = suite.quality(self.root, self.plan, data)
        self.assertAlmostEqual(q["selection"]["candidate"], 0.56)
        row = q["metrics"]["lddt_intra_protein"]["arms"]["candidate"]
        self.assertAlmostEqual(row["delta"], 0.01)
        self.assertIsNone(row["ci95"])
        self.assertEqual(q["metrics"]["gdt_ts"]["arms"]["candidate"]["ci95"], [0, 0])
        suite.report(self.root, self.plan, data, q)
        html = (self.root / "comparison.html").read_text()
        self.assertEqual(html.count("<svg"), 3)
        self.assertIn("Paired 95% interval", html)
        for plot in ("quality", "performance", "loss"):
            path = self.root / f"{plot}.svg"
            ElementTree.parse(path)
            for label in (suite.LABELS[a] for a in data):
                self.assertIn(label, path.read_text())

    def test_training_curves(self):
        rank = self.root / "baseline/native/metrics/rank-00000.jsonl"
        rows = [json.loads(line) for line in rank.read_text().splitlines()]
        rows[1]["microbatches"][0]["components"]["confidence_loss"] = 0.5
        rank.write_text("".join(json.dumps(row) + "\n" for row in rows))
        training.export(self.root, self.plan)
        timing = suite.timings(self.root, self.plan)
        suite.report(self.root, self.plan, timing)
        report = json.loads((self.root / "comparison.json").read_bytes())
        suite.check_loss_deltas(timing)
        timing["candidate"][0]["max_loss_delta"] = 1
        with self.assertRaisesRegex(ValueError, "maximum loss delta"):
            suite.check_loss_deltas(timing)
        curves = training.load(self.root, report)
        self.assertEqual(curves["native-1"]["confidence_loss"][:2], [0.5, None])
        self.assertEqual(curves["native-1"]["confidence_loss_count"][:2], [1, 0])
        self.assertEqual(curves["native-1"]["elapsed_s"][-1], 400)
        self.assertEqual(curves["native-1"]["valid_tokens"][0], 2400)
        csv_path = self.root / "training.csv"
        csv_path.write_text(
            csv_path.read_text().replace(
                "native-1,native,201,", "native-1,native,202,", 1
            )
        )
        with self.assertRaisesRegex(ValueError, "checksum"):
            training.load(self.root, report)
        del report["training_sha256"]
        with self.assertRaisesRegex(ValueError, "order"):
            training.load(self.root, report)

    def test_turbo_suite(self):
        extra = ("turboatt", "turbomul", "turbo")
        self.make_runs(extra)
        self.plan.update(
            turbo_runtime=123, arms=(*suite.ARMS[:-1], *extra, "candidate")
        )
        self.test_report()
        path = self.root / "baseline/turbo/dispatch.json"
        calls = json.loads(path.read_text())
        del calls["turbo_trimul"]
        path.write_text(json.dumps(calls))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            suite.timings(self.root, self.plan)

    def test_reject_mismatches(self):
        data = suite.timings(self.root, self.plan)
        path = self.root / "quality/candidate/1/scores.json"
        record = json.loads(path.read_text())
        del record["targets"]["7vus"]["lddt_intra_protein"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            suite.quality(self.root, self.plan, data)
        path = self.root / "candidate/candidate/metrics/rank-00000.jsonl"
        path.write_text(
            path.read_text().replace(
                '"crop_sha256": "test"', '"crop_sha256": "other"', 1
            )
        )
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            suite.timings(self.root, self.plan)

    def test_candidate_gate(self):
        self.plan.update(
            name="my-idea",
            changes={"openfold3/test.py": ["a", "b"]},
            expected_calls=["openfold3.test:forward"],
        )
        with self.assertRaisesRegex(ValueError, "Missing candidate call"):
            suite.timings(self.root, self.plan)
        path = self.root / "candidate/candidate/dispatch.json"
        calls = json.loads(path.read_text())
        calls["openfold3.test:forward"] = 2
        path.write_text(json.dumps(calls))
        data = suite.timings(self.root, self.plan)
        suite.report(
            self.root, self.plan, data, suite.quality(self.root, self.plan, data)
        )
        self.assertIn("my-idea,native,100.0", (self.root / "candidate.csv").read_text())
        self.assertIn("my-idea", (self.root / "performance.svg").read_text())
        self.plan["compile_triangles"] = True
        with self.assertRaisesRegex(ValueError, "compiler evidence"):
            suite.timings(self.root, self.plan)
        calls.update(TriangleAttention=1, TriangleMultiplicativeUpdate=1)
        path.write_text(json.dumps(calls))
        for i in range(8):
            receipt = path.parent / f"compiler-{i:05d}.json"
            receipt.write_text(
                json.dumps({s: {"graphs": 1, "kernels": 2} for s in ("1", "20", "200")})
            )
        suite.timings(self.root, self.plan)
        receipt.write_text('{"20":{"graphs":0,"kernels":0}}')
        with self.assertRaisesRegex(ValueError, "No generated"):
            suite.timings(self.root, self.plan)

    def test_wrong_checkpoint(self):
        data = suite.timings(self.root, self.plan)
        path = self.root / "quality/candidate/0/scores.json"
        score = json.loads(path.read_text())
        score["checkpoint"] = "native"
        path.write_text(json.dumps(score))
        with self.assertRaisesRegex(ValueError, "Wrong endpoint"):
            suite.quality(self.root, self.plan, data)
