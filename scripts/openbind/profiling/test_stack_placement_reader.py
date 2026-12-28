"""Offline campaign fixtures for the clean 2×4 versus 1×8 stack report."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import observations, rerun
from scripts.openbind.profiling import stack_placement as reader
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_observations import sample


def campaign(root, job, seconds):
    ref = job == 9310
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="turbo",
        crop=768,
        candidate_name="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        experiment="stack-compile",
        matched_screen=ref,
    )
    if ref:
        key = "candidate-1"
        plan.update(
            nodes=1, per_node=8, train_seed=42, observe=1, observation_hashes=True
        )
    else:
        key = "candidate-placement"
        rerun.stack_placement_plan(plan)
    write(root / "plan.json", plan)
    per = plan["per_node"]
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(
        f"candidate {key} {job}\n" + ("baseline turbo-1 9311\n" if ref else "")
    )
    base = root / "candidate"
    old, path = fixture(base, key, str(job), 8)
    folder = old.rename(base / "turbo-768-off.job12345")
    run = path.rename(base / "runs" / f"compare-turbo-768-{job}")
    (base / "plan" / key).write_text(str(folder))
    (folder / "run").write_text(str(run))
    (folder / "node").write_text("private" if ref else "private,other")
    (folder / "config").write_text("turbo 768 off 232 238 400 0")
    stage = root.parents[1]
    checkpoint = stage / "runs/parent-cueq-384-8051/checkpoints/last.ckpt"
    config = run / "runner.yaml"
    config.write_text(
        f"experiment_settings:\n  output_dir: {run}\n"
        f"  restart_checkpoint_path: {checkpoint}\n"
        "  seed: 42\ndata_module_args:\n  data_seed: 42\n  batch_size: 1\n"
        "  num_workers: 1\n  epoch_len: 1600\npl_trainer_args:\n"
        f"  num_nodes: {plan['nodes']}\n  devices: {per}\n"
    )
    hooks = [
        f"scripts/openbind/{k}.py"
        for k in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    ]
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(config)}  {config}\n{'a' * 64}  {checkpoint}\n"
        f"{rerun.sha(stage / 'pilot.sha256')}  {stage}/pilot.sha256\n"
        + "".join(f"{rerun.sha(base / 'src' / name)}  {name}\n" for name in hooks)
    )
    write(
        run / "dispatch.json",
        {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "_cueq_triangle_attn": 16,
            "turbo_trimul_fallback": 16,
            rerun.NORM_CALL: 492,
            rerun.GRAD_CALL: 468,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
        },
    )
    receipt = reader.read(run / "verified.json")
    receipt.update(
        model_entries=4890,
        ema_entries=4890,
        adam_slots=4147,
        online_delta=dict(trunk_max_abs=1.0),
        ema_delta=dict(trunk_max_abs=0.1),
    )
    write(run / "verified.json", receipt)
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    for rank in range(8):
        device = f"{job * 10 + rank:064x}"
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0].update(device_assignment=device, turbo_backend="turbo")
        rows[0]["requested_backends"]["use_cueq_triangle_kernels"] = False
        for row in rows[1:-2]:
            (m,) = row["microbatches"]
            m.update(tokens=768, crop_sha256=f"{row['step'] * 10 + rank:064x}")
            row.update(seconds=seconds, peak_reserved_bytes=456)
            if not ref and rank == 0 and row["step"] == 225:
                m["components"]["loss"] = row["loss"] = 2.0
        rows[-2]["timed_seconds"] = 180 * seconds
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(
            run / f"chunk-{rank:05d}.json",
            [
                dict(
                    rank=rank,
                    step=s,
                    backend="inductor",
                    threads=2,
                    calls=32,
                    graphs=1,
                    height=s * 10 + rank,
                    smoke=False,
                )
                for s in range(201, 401)
            ],
        )
        # An unrelated monotonic clock on node two. Energy moves at 630 W
        # even though most direct readings are either lower or at partial load.
        offset = 86400 * (rank // per)
        write(
            obs / f"gpu-{rank:05d}.json",
            dict(
                device=device,
                rank=rank,
                local=rank % per,
                node=rank // per,
                job=str(job),
                samples=[
                    dict(
                        sample(t),
                        t=t + offset,
                        temp=55,
                        limit_w=700,
                        mj=t * 630000,
                        watts=630 if t % 4 == 1 else 500,
                        gpu=100 if t % 8 == 1 else 50,
                    )
                    for t in range(1, seconds * 200 + 5, 2)
                ],
                bounds=[[200 + i, 2 + offset + i * seconds] for i in range(201)],
            ),
        )
    summary = reader.compare_runs.load_run(run)[0]
    write(run / "summary.json", summary)
    audit = reader.read(folder / "audit.json")
    audit["audit"] = "audit-8050"
    audit["matches"][0]["run"] = run.name
    hashes = audit["epochs"][1]["input_hashes"]
    for k in ("tokens", "crop_sha256"):
        hashes[k] = summary["input_hashes"][k]
    write(folder / "audit.json", audit)
    if ref:
        write(
            root / "comparison.json",
            dict(plan=plan, observation_sha256=observations.fingerprints(root)),
        )
    return folder, run, obs


class StackPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = Path(tmp.name).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private dataset")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.root = stage / "profiling/private"
        cls.archive = (stage / rerun.PHASE_PROBE_REFERENCE).parents[2]
        cls.folder, cls.directory, cls.obs = campaign(cls.root, 9500, 4)
        _, cls.ref, cls.ref_obs = campaign(cls.archive, 9310, 5)

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "9500"],
            input=Path(reader.__file__).read_text(),
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            capture_output=True,
            text=True,
        )

    def test_staged_reader(self):
        result = self.stdin()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        run = report["candidate"]
        comparison = report["comparison"]
        self.assertNotIn("speedup", result.stdout)
        self.assertEqual(comparison["cross_node_ratio"], 1.25)
        self.assertEqual(comparison["all_updates_ratio"], 1.25)
        self.assertEqual(comparison["max_abs_mean_loss_delta"], 1 / 8)
        self.assertEqual(comparison["compiled_calls"], 51200)
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["matched_samples"], 1600)
        self.assertEqual(run["valid_tokens_per_second"], 602)
        self.assertEqual(run["p95_max_rank_seconds"], 4)
        self.assertEqual(run["peak_reserved_bytes"], 456)
        self.assertEqual(run["telemetry"]["joules"], 630 * 720 * 8)
        self.assertEqual(len(run["node_telemetry"]), 2)
        self.assertEqual(len(report["reference"]["node_telemetry"]), 1)
        power = run["power"]
        self.assertEqual(power["samples"], 360 * 8)
        self.assertEqual(power["full_near_limit"], 90 * 8)
        self.assertEqual(power["near_limit"], 180 * 8)
        self.assertEqual(power["intervals_near"], 359 * 8)
        self.assertEqual(power["updates_near"], 180 * 8)
        self.assertEqual(power["max_update_w"], 630)
        self.assertEqual(power["p95_w"], 630)
        for marker in ("private", "sha256", str(self.root), "example", "a" * 64):
            self.assertNotIn(marker, result.stdout)

    def test_placement_attempt_and_sources(self):
        for path, before, after in (
            (self.root / "plan.json", '"per_node": 4', '"per_node": 8'),
            (self.root / "submission/ids", "9500", "9600"),
            (self.folder / "node", "other", "private"),
            (self.folder / "config", "off", "markers"),
            (self.folder / "job.log", "depth=8", "depth=12"),
            (self.root / "candidate.patch", "diff", "DIFF"),
            (
                self.root / "candidate/src/scripts/openbind/dispatch.py",
                "import",
                "IMPORT",
            ),
            (self.directory / "inputs.sha256", "8051", "8052"),
            (self.directory / "runtime-8399.sha256", "d" * 64, "c" * 64),
            (self.directory / "dispatch.json", ": 492", ": 491"),
            (self.directory / "chunk-00007.json", '"graphs": 1', '"graphs": 2'),
        ):
            with (
                self.subTest(path=path),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, 9500)

    def test_unmatched_historical_reference(self):
        for path, before, after in (
            (self.ref / "chunk-00004.json", '"height": 3994', '"height": 3995'),
            (self.archive / "submission/ids", "9310", "9311"),
            (self.ref_obs / "gpu-00005.json", '"temp": 55', '"temp": 56'),
        ):
            with (
                self.subTest(path=path),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, 9500)

    def test_rank_evidence(self):
        gpu = self.obs / "gpu-00001.json"
        metrics = self.directory / "metrics/rank-00001.jsonl"
        for path, before, after in (
            (metrics, '"finite": true', '"finite": false'),
            (metrics, '"lr": 0.01', '"lr": 0.02'),
            (metrics, '"loss": 1.0}', '"loss": 1.0, "other": NaN}'),
            (metrics, '"valid_tokens": 301', '"valid_tokens": 300'),
            (metrics, '"peak_allocated_bytes": 123', '"peak_allocated_bytes": 0'),
            (
                self.directory / "summary.json",
                '"p95_max_rank_seconds": 4',
                '"p95_max_rank_seconds": 9',
            ),
            (
                self.directory / "verified.json",
                '"adam_slots": 4147',
                '"adam_slots": 4146',
            ),
            (self.folder / "audit.json", "audit-8050", "audit-8051"),
            (gpu, '"node": 0', '"node": 1'),
            (gpu, '"limit_w": 700', '"limit_w": 600'),
            (gpu, '"mj": 630000,', '"mj": 99999999,'),
            (gpu, '"t": 3,', '"t": 1,'),
            (gpu, '"watts": 630,', '"watts": -1,'),
            (gpu, "[230, 122]", "[230, 123]"),
            (gpu, f"{95001:064x}", "a" * 64),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, 9500)

    def test_redacted_failure(self):
        with replaced(self.folder / "run", "compare-turbo-768", "private-material"):
            result = self.stdin()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Placement verification failed", result.stderr)
        self.assertNotIn("private", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
