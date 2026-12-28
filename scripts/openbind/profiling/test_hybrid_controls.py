"""Five local CPU fixtures plus independent checks against the archived controls."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hybrid_controls as probe
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write

ARCHIVES = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
)
CORE = f"{probe.digest(b'example')}  openfold3/stub.py\n"


def make(root, job, index):
    side, key = ("candidate", "candidate-1") if index == 0 else ("baseline", "turbo-1")
    base = root / side
    base.mkdir(parents=True)
    attempt, old = fixture(base, key, str(job), 8)
    run = old.rename(old.with_name(f"compare-turbo-768-{job}"))
    (attempt / "run").write_text(str(run))
    (attempt / "config").write_text("turbo 768 off 232 238 400 0")
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(f"{side} {key} {job}\n")
    (base / "preflight").mkdir()
    (base / "preflight/core").write_text(CORE)
    (base / "src/openfold3").mkdir(parents=True)
    (base / "src/openfold3/stub.py").write_text("example")
    helpers = base / "src/scripts/openbind"
    helpers.mkdir(parents=True)
    hooks = ""
    for k in probe.HOOKS:
        content = str(index % 2) if k == "dispatch" else k
        (helpers / f"{k}.py").write_text(content)
        hooks += f"{probe.digest(content.encode())}  scripts/openbind/{k}.py\n"
    (base / "preflight/helpers").write_text(hooks)
    write(
        root / "plan.json",
        dict(
            case="suite",
            experiment=probe.JOBS[job],
            candidate_backend="turbo",
            reference=probe.BASE,
            candidate_head=probe.BASE,
            turbo_runtime=8399,
            pairs=1,
            crop=768,
            nodes=1,
            per_node=8,
            train_seed=42,
            shared_prefetch=8,
            matched_screen=True,
            jobs=[[side, key, "off"]],
            manifests={
                f"{side}/core": probe.digest(CORE.encode()),
                f"{side}/helpers": probe.digest(hooks.encode()),
            },
        ),
    )
    config = run / "runner.yaml"
    config.write_text(
        f"  output_dir: {run}\n  seed: 42\n  data_seed: 42\n  num_workers: 1\n"
        "  devices: 8\n  num_nodes: 1\n  batch_size: 1\n  epoch_len: 1600\n"
    )
    (run / "inputs.sha256").write_text(
        f"{probe.digest(config.read_bytes())}  runner.yaml\n"
        f"{'a' * 64}  /parent-cueq-384-8051/checkpoints/last.ckpt\n"
        f"{'b' * 64}  pilot.sha256\n" + hooks
    )
    write(run / "dispatch.json", probe.CALLS)
    ckpt = probe.read(run / "verified.json")
    ckpt.update(
        model_entries=4890,
        ema_entries=4890,
        adam_slots=4147,
        online_delta=dict(trunk_max_abs=0.1),
        ema_delta=dict(trunk_max_abs=0.01),
    )
    write(run / "verified.json", ckpt)
    for rank in range(8):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[0].update(
            device_assignment=f"{job * 10 + rank:064x}", turbo_backend="turbo"
        )
        rows[0]["requested_backends"]["use_cueq_triangle_kernels"] = False
        for r in rows[1:-2]:
            (m,) = r["microbatches"]
            m["tokens"] = 768
            r["seconds"] = 10.0 + index
            if r["step"] == 210 and rank == 2:
                m["components"]["loss"] = r["loss"] = 1.0 + index
                m["grad_norm"] = r["grad_norm"] = 1.0 + index * 10
        rows[-2]["timed_seconds"] = 180 * (10 + index)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = probe.load_run(run)[0]
    write(run / "summary.json", summary)
    audit = probe.read(attempt / "audit.json")
    audit["audit"] = "audit-8050"
    audit["epochs"][1]["input_hashes"]["tokens"] = summary["input_hashes"]["tokens"]
    audit["matches"][0]["run"] = run.name
    write(attempt / "audit.json", audit)
    return attempt, run


class ControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.roots = [Path(tmp.name) / str(j) for j in probe.JOBS]
        cls.records = [
            make(root, j, i)
            for i, (root, j) in enumerate(zip(cls.roots, probe.JOBS, strict=True))
        ]
        pins = patch.multiple(
            probe,
            CORE=probe.digest(CORE.encode()),
            OBSERVERS={probe.digest(b"0"), probe.digest(b"1")},
        )
        pins.start()
        cls.addClassCleanup(pins.stop)

    def test_dispersion(self):
        r = probe.extract(self.roots)
        self.assertEqual(
            (r["distinct_rank_placements"], r["instrumentation_versions"]), (5, 2)
        )
        self.assertAlmostEqual(r["timing_range_pct"], 40)
        self.assertEqual(len(r["pairs"]), 10)
        p = r["pairs"][0]
        self.assertEqual(p["jobs"], [9095, 9199])
        self.assertEqual(p["threshold_crossings"], 1)
        self.assertAlmostEqual(p["absolute_update_loss_gap"]["mean"], 1 / 1600)
        self.assertAlmostEqual(p["absolute_update_loss_gap"]["maximum"], 1 / 8)
        self.assertAlmostEqual(p["absolute_sample_norm_gap"]["mean"], 10 / 1600)
        self.assertAlmostEqual(p["absolute_mean_capped_gap"], 9 / 1600)
        self.assertEqual(r["controls"][1]["preclip"]["above_threshold"], 1)
        encoded = json.dumps(r, allow_nan=False)
        for marker in (
            "sha256",
            "placement_id",
            "example",
            str(self.roots[0]),
            "a" * 64,
            '"step"',
        ):
            self.assertNotIn(marker, encoded)

    def test_bad_receipts(self):
        attempt, run = self.records[0]
        base = attempt.parent
        for path, before, after in (
            (self.roots[0] / "submission/ids", "9095", "9311"),
            (base / "src/openfold3/stub.py", "example", "changed"),
            (base / "preflight/helpers", "dispatch.py", "unused.py"),
            (self.roots[0] / "plan.json", '"train_seed": 42', '"train_seed": 43'),
            (attempt / "job.log", "depth=8", "depth=12"),
            (run / "inputs.sha256", "8051", "8052"),
            (run / "dispatch.json", '"turbo_trimul": 360', '"turbo_trimul": 359'),
            (run / "verified.json", '"lr": 0.01', '"lr": 0.02'),
            (run / "verified.json", '"trunk_max_abs": 0.1', '"trunk_max_abs": 0'),
            (
                attempt / "audit.json",
                '"matched_samples": 1600',
                '"matched_samples": 1599',
            ),
            (run / "summary.json", '"timed_updates": 180', '"timed_updates": 179'),
            (run / "metrics/rank-00000.jsonl", '"seconds": 10.0', '"seconds": -1.0'),
            (run / "metrics/rank-00001.jsonl", '"lr": 0.01', '"lr": 0.02'),
            (run / "metrics/rank-00002.jsonl", '"recycles": 1', '"recycles": 2'),
            (run / "metrics/rank-00003.jsonl", '"grad_norm": 1.0', '"grad_norm": 2.0'),
        ):
            with (
                self.subTest(file=path.name, before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                probe.control(self.roots[0], 9095)

    def test_cross_control_schedule(self):
        # A consistent LR change on all ranks leaves that run's summary
        # unchanged. Its trajectory must still match the other controls.
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in (self.records[2][1] / "metrics").glob("*.jsonl"):
                stack.enter_context(replaced(p, '"lr": 0.01', '"lr": 0.02'))
            with self.assertRaisesRegex(ValueError, "schedule"):
                probe.extract(self.roots)

    def test_stdin_redaction(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-", *(str(r) for r in self.roots[::-1])],
            input=Path(probe.__file__).read_bytes(),
            capture_output=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"Control validation failed", result.stderr)
        self.assertFalse(result.stdout)
        self.assertNotIn(str(self.roots[0].parent).encode(), result.stderr)


class ArchiveTest(unittest.TestCase):
    @unittest.skipUnless(
        (ARCHIVES / "hybrid-attn-prefetch-8-1x8-768").is_dir(),
        "Raw campaign receipts not bundled with runner",
    )
    def test_collected_controls(self):
        curves = []
        for j, experiment in probe.JOBS.items():
            root = ARCHIVES / (experiment + "-prefetch-8-1x8-768")
            pair = probe.read(root.with_name(root.name + "-tails.json"))
            arm = "candidate" if j == 9095 else "control"
            self.assertEqual(pair["jobs"][int(j == 9095)], j)
            self.assertEqual(pair[arm]["count"], 1600)
            if j not in (9095, 9199):
                continue
            base, key, run, _, hooks = probe.campaign(root, j)
            (folder,) = base.glob("turbo-768-off.*")
            summary = probe.read(run / "summary.json")
            probe.metadata(run, folder, hooks, summary)
            self.assertEqual(pair[arm]["mean"], summary["mean_preclip_grad_norm"])
            curve = probe.read(root / "comparison.json")["timings"][key[:-2]][0]["loss"]
            self.assertEqual(len(curve), 200)
            curves.append(curve)
        self.assertAlmostEqual(probe.gaps(*curves)["mean"], 0.003033981993794441)


if __name__ == "__main__":
    unittest.main()
