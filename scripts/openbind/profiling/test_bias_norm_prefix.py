"""Exercise the actual private 768-token snapshot on CPU with synthetic receipts."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from scripts.openbind.profiling import bias_norm_prefix as prefix
from scripts.openbind.profiling import compile_chunk, pair_layout, rerun
from scripts.openbind.profiling.test_bias_norm_live import fixture
from scripts.openbind.profiling.test_verify_pair_grad import receipts

JOB = 9900
PREPARE = """
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun
rerun.prepare(Path(sys.argv[1]), "suite", rerun.BASE, 1, crop=768, candidate="turbo",
              turbo_runtime=8399, shared_prefetch=8, gate_check=True,
              experiment="stack-compile")
"""


def layout():
    blocks = dict(msa=4, trunk=48, confidence=4)
    return dict(
        blocks=blocks,
        records=[
            dict(
                family=family,
                site=site,
                edge=edge,
                dtype="float32" if family == "confidence" else "bfloat16",
                shape=[1, 768, 768, 128],
                stride=[75497472, 98304, 128, 1],
                grad_enabled=1,
                count=n,
            )
            for family, n in (("msa", 12), ("trunk", 144), ("confidence", 8))
            for site, edge in pair_layout._ORDER
        ],
    )


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def snapshot(root):
    folder = prefix.stage(root / "trial")
    campaign = root / "repeat-1234abcd"
    campaign.mkdir()
    subprocess.run(
        [sys.executable, "-BS", "-c", PREPARE, str(campaign)],
        cwd=folder.parents[2],
        check=True,
    )
    base = campaign / "candidate"
    attempt = base / "turbo-768-markers.example"
    run = base / "runs" / f"compare-turbo-768-{JOB}"
    for path in (campaign / "submission", base / "plan", attempt, run):
        path.mkdir()
    (campaign / "submission/ids").write_text(f"candidate candidate-smoke {JOB}\n")
    (base / "plan/candidate-smoke").write_text(str(attempt) + "\n")
    (attempt / "id").write_text(str(JOB))
    (attempt / "run").write_text(str(run))
    (attempt / "partial-verified").touch()
    write(attempt / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    write(
        run / "dispatch.json",
        {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "turbo_trimul_fallback": 16,
            "_cueq_triangle_attn": 16,
            rerun.NORM_CALL: 492,
            rerun.GRAD_CALL: 468,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
        },
    )
    for rank in range(8):
        place = attempt / f"rank-{rank}"
        place.mkdir()
        write(
            place / "bias-norm-checks.json",
            [
                dict(rank=rank, step=i, proof=fixture(n))
                for i, n in enumerate((1, 3, 1, 2, 1), 201)
            ],
        )
        write(
            place / "update-checks.json",
            [dict(row, rank=rank, crop=768) for row in receipts()],
        )
        write(
            run / f"chunk-{rank:05}.json",
            [
                dict(
                    rank=rank,
                    step=i,
                    calls=32,
                    graphs=1,
                    backend="inductor",
                    threads=2,
                    smoke=True,
                    height=128,
                    sampled=1,
                    rng_equal=True,
                    within_tolerance=True,
                    **dict.fromkeys(compile_chunk._ERRORS, 0.0),
                )
                for i in range(201, 206)
            ],
        )
    write(attempt / "rank-0/pair-layout.json", layout())
    return campaign, attempt, run


@contextmanager
def change(path, fn):
    before = path.read_bytes()
    try:
        data = json.loads(before)
        fn(data)
        write(path, data)
        yield
    finally:
        path.write_bytes(before)


class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.campaign, cls.attempt, cls.run_dir = snapshot(root)
        cls.src = cls.campaign / "candidate/src/scripts/openbind/profiling"

    def read(self, valid=True):
        p = subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            input=prefix.emit(),
            cwd=self.campaign,
            env={**os.environ, "PYTHONPATH": "candidate/src"},
            text=True,
            capture_output=True,
            timeout=25,
        )
        if valid:
            self.assertEqual(p.returncode, 0, p.stderr)
            return json.loads(p.stdout)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Invalid proof", p.stderr)
        self.assertEqual(p.stdout, "")

    def test_sources_and_install_order(self):
        src = self.src.parents[2] / "openfold3/core/model"
        for file, digest in (
            (src / "latent/pairformer.py", prefix.live.PAIR),
            (src / "layers/attention_pair_bias.py", prefix.live.ATTENTION),
            (src / "primitives/normalization.py", prefix.live.STOCK),
            (self.src / "pair_norm_bf16.py", prefix.live.BF16),
            (self.src / "pair_norm_grad.py", prefix.live.NORM),
            (self.src / "bias_norm_live.py", prefix.LIVE),
        ):
            self.assertEqual(rerun.sha(file), digest)
        text = (self.src / "trace_rank.py").read_text()
        self.assertLess(
            text.index("pair_smoke(self, pl_module.model, plan)"),
            text.index("self.kernel_trial = bias_norm_live"),
        )
        self.assertLess(
            text.index("self.kernel_trial = bias_norm_live"),
            text.index("self.kernel_tracker = self.kernel_trial.install("),
        )
        self.assertIn("state.grad_probe = verify_pair_grad.install(rank)", text)
        self.assertNotIn("gate_observer", text)
        for name, digest in prefix.PINS.items():
            self.assertEqual(rerun.sha(rerun.HERE / name), digest)
        self.assertIn("00:15:00", (self.src / "launch.sh").read_text())

    def test_positive(self):
        data = self.read()
        report = prefix.collect(data, JOB)
        self.assertTrue(report["passed"])
        self.assertEqual(report["totals"]["outputs"], 6912)
        self.assertEqual(report["totals"]["backward"], 1920)
        self.assertEqual(report["native_gradient_checks"], 6240)
        self.assertEqual(report["compiled_calls"], 1280)
        for key, v in (
            ("job", JOB + 1),
            ("compiled_calls", 1279),
            ("native_gradient_checks", True),
            ("observer_sha256", "x"),
            ("helpers_sha256", "0" * 64),
            ("per_rank_update", data["per_rank_update"][1:]),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                prefix.collect(dict(data, **{key: v}), JOB)

    def test_valid_miss(self):
        def miss(rows):
            row = rows[-1]["proof"]
            row["passed"] = False
            row["relative_l2"]["input"] = 0.0002
            row["max_abs"]["input"] = 1.0
            row["different"]["input"] = 3

        path = self.attempt / "rank-7/bias-norm-checks.json"
        with change(path, miss):
            report = prefix.collect(self.read(), JOB)
            self.assertFalse(report["passed"])
            self.assertEqual(report["different"]["input"], 3)
            self.assertEqual(report["relative_l2"]["input"], 0.0002)
            self.assertEqual(report["max_abs"]["input"], 1.0)

    def test_reject_changed_sources_and_incomplete_replays(self):
        for path, fn in (
            (self.attempt / "prefix.json", lambda x: x.update(matched=39)),
            (
                self.attempt / "rank-3/bias-norm-checks.json",
                lambda x: x[1].update(proof=fixture(1)),
            ),
            (
                self.attempt / "rank-7/bias-norm-checks.json",
                lambda x: x[-1].update(rank=1),
            ),
            (
                self.attempt / "rank-0/update-checks.json",
                lambda x: x[2].update(calls=155),
            ),
            (
                self.run_dir / "chunk-00006.json",
                lambda x: x[-1].update(rng_equal=False),
            ),
            (self.run_dir / "dispatch.json", lambda x: x.update(turbo_attention=359)),
        ):
            with self.subTest(file=path.name), change(path, fn):
                self.read(False)
        file = self.src / "trace_rank.py"
        original = file.read_bytes()
        try:
            file.write_bytes(original + b"\n")
            self.read(False)
        finally:
            file.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
