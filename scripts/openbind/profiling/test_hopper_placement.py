"""Exercise the stdin exporter using isolated launch snapshots and fake GPU logs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.openbind.profiling import hopper_placement as hp
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_observations import sample


def write(path, obj):
    path.write_text(json.dumps(obj))


@contextmanager
def replaced(path, before, after):
    old = path.read_text()
    assert before in old
    try:
        path.write_text(old.replace(before, after, 1))
        yield
    finally:
        path.write_text(old)


def fixture(root, nodes, job, seconds, suite=False):
    root.mkdir()
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="cueq",
        turbo_runtime=8399,
        experiment="prefetch-8",
        matched_screen=True,
    )
    per = 16 // nodes
    plan.update(
        nodes=nodes,
        per_node=per,
        train_seed=42,
        parent_job=8433,
        audit_job=8431,
        observe=1,
    )
    if suite:
        key = "candidate-1"
        plan.update(observation_hashes=True)
    else:
        key = "placement"
        rerun.placement_plan(root, plan)
    write(root / "plan.json", plan)
    side = root / "candidate"
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    folder = side / "private-attempt"
    folder.mkdir()
    (side / "plan").mkdir()
    (side / "plan" / key).write_text(str(folder))
    run = side / "runs" / f"compare-cueq-384-{job}"
    (run / "metrics").mkdir(parents=True)
    (folder / "run").write_text(str(run))
    (folder / "id").write_text(job)
    (folder / "verified").touch()
    (folder / "config").write_text("cueq 384 off 232 238 400 0")
    (folder / "job.log").write_text(
        "private\n"
        + "".join(
            f"{r}: OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
            for r in range(16)
        )
    )
    (run / "runner.yaml").write_text(
        f"experiment_settings:\n  seed: 42\n  output_dir: {run}\n"
        "data_module_args:\n  data_seed: 42\n  num_workers: 1\n"
        "  batch_size: 1\n  epoch_len: 3200\n"
        f"pl_trainer_args:\n  devices: {per}\n  num_nodes: {nodes}\n"
    )
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(run / 'runner.yaml')}  runner.yaml\n"
        f"{'a' * 64}  /private/parent-native-384-8433/checkpoints/last.ckpt\n"
        f"{'b' * 64}  /private/pilot.sha256\n"
        f"{'c' * 64}  metrics.py\n"
    )
    (run / "runtime-8399.sha256").write_text("d" * 64)
    write(run / "dispatch.json", dict(_cueq_triangle_attn=1, _cueq_triangle_mult=1))
    write(
        run / "verified.json",
        dict(
            global_step=400,
            next_epoch=2,
            lr=0.0003,
            model_entries=5,
            ema_entries=5,
            adam_slots=3,
            sha256="e" * 64,
            online_delta=dict(trunk_max_abs=1),
            ema_delta=dict(trunk_max_abs=1),
        ),
    )
    for rank in range(16):
        device = hp.sha(f"private-{nodes}-{rank}".encode())
        rows = [
            dict(
                event="start",
                step=200,
                epoch=1,
                rank=rank,
                world_size=16,
                requested_backends={"use_cueq_triangle_kernels": True},
                precision="bf16-mixed",
                matmul_precision="high",
                device="private H100",
                torch_version="2.10.0+cu128",
                diffusion_samples=32,
                device_assignment=device,
            )
        ]
        for i in range(200):
            loss = 1.25 if i == 198 and nodes == 4 else 1.0
            draw = dict(
                pdb_id=["private"],
                preferred_chain_or_interface=["private"],
                batch_idx=i,
                tokens=384,
                valid_tokens=350,
                grad_norm=1.0,
                recycles=i % 4,
                crop_sha256=hp.sha(f"private-{i}-{rank}".encode()),
                components=dict(loss=loss),
            )
            rows.append(
                dict(
                    event="update",
                    step=i + 201,
                    local_step=i + 1,
                    rank=rank,
                    epoch=1,
                    microbatches=[draw],
                    lr=0.0003,
                    finite=True,
                    grad_norm=1.0,
                    loss=loss,
                    seconds=seconds,
                    peak_allocated_bytes=16,
                    peak_reserved_bytes=32,
                )
            )
        rows.extend(
            [
                dict(
                    event="epoch_end",
                    step=400,
                    rank=rank,
                    epoch=1,
                    timed_seconds=seconds * 180,
                    timed_updates=180,
                ),
                dict(event="end", step=400, rank=rank),
            ]
        )
        (run / f"metrics/rank-{rank:05d}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        write(
            obs / f"gpu-{rank:05d}.json",
            dict(
                rank=rank,
                local=rank % per,
                node=rank // per,
                job=job,
                device=device,
                samples=[
                    dict(sample(t), limit_w=110, gpu=100)
                    for t in range(1, 200 * seconds + 5, 2)
                ],
                bounds=[[200 + i, 2 + i * seconds] for i in range(201)],
            ),
        )
    summary = hp.load_run(run)[0]
    write(run / "summary.json", summary)
    hashes = dict(summary["input_hashes"])
    del hashes["recycles"]
    hashes["valid_tokens"] = hp.sha(json.dumps([[350] * 16] * 200).encode())
    write(
        folder / "audit.json",
        dict(
            audit="audit-8431",
            matches=[dict(run=run.name, epoch=1, matched_samples=3200)],
            epochs=[{}, dict(epoch=1, samples=3200, input_hashes=hashes)],
        ),
    )
    if suite:
        write(
            root / "comparison.json",
            dict(plan=plan, observation_sha256=hp.observations.fingerprints(root)),
        )
    return run


class PlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.candidate = Path(tmp.name) / "candidate-root"
        cls.reference = Path(tmp.name) / "reference-root"
        cls.control = Path(tmp.name) / "control-root"
        cls.directory = fixture(cls.candidate, 4, "999991", 1)
        fixture(cls.reference, 2, "999992", 2, suite=True)
        fixture(cls.control, 2, "999993", 2)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-", *args],
            input=Path(hp.__file__).read_text(),
            cwd=self.candidate,
            env={**os.environ, "PYTHONPATH": "candidate/src"},
            capture_output=True,
            text=True,
        )

    def test_cli(self):
        proc = self.cli("../reference-root")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("private", proc.stdout)
        self.assertNotIn("999991", proc.stdout)
        result = json.loads(proc.stdout)

        def numeric(value):
            if isinstance(value, dict):
                return all(map(numeric, value.values()))
            if isinstance(value, list):
                return all(map(numeric, value))
            return type(value) in (int, float)

        self.assertTrue(numeric(result))
        delta = result["comparison"]
        self.assertNotIn("speedup", delta)
        self.assertEqual(delta["cross_node_ratio"], 2)
        self.assertEqual(delta["max_abs_mean_loss_delta"], 0.25)
        self.assertEqual(delta["worst_step"], 399)
        candidate = result["candidate"]
        self.assertEqual(candidate["valid_tokens_per_second"], 16 * 350)
        self.assertEqual(candidate["power"]["full_near_limit"], 16 * 90)
        self.assertEqual(candidate["telemetry"]["j_update"], 1600)
        self.assertEqual(json.loads(self.cli().stdout), dict(candidate=candidate))

    def test_same_and_alternative_placements(self):
        self.assertIn(
            "cross_node_ratio", hp.report(self.candidate, self.control)["comparison"]
        )
        same = hp.report(self.control, self.reference)["comparison"]
        self.assertEqual(same["speedup"], 1)
        self.assertNotIn("cross_node_ratio", same)
        with self.assertRaisesRegex(ValueError, "independent"):
            hp.report(self.control, self.control)

    def test_invalid_receipts(self):
        attempt = self.candidate / "candidate/private-attempt"
        cases = (
            (self.candidate / "plan.json", '"parent_job": 8433', '"parent_job": 1234'),
            (self.candidate / "candidate/preflight/core", "openfold3/", "other/"),
            (attempt / "job.log", "depth=8", "depth=4"),
            (attempt / "audit.json", "3200", "3199"),
            (
                self.directory / "metrics/rank-00015.jsonl",
                hp.sha(b"private-4-15"),
                hp.sha(b"private-4-0"),
            ),
            (
                self.directory / "verified.json",
                '"trunk_max_abs": 1',
                '"trunk_max_abs": 0',
            ),
            (self.directory / "dispatch.json", "_cueq_triangle_attn", "wrong"),
            (
                self.candidate / "observations/placement/gpu-00015.json",
                "[201, 3]",
                "[201, 3.5]",
            ),
        )
        for path, before, after in cases:
            with (
                self.subTest(path=path.name),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                hp.report(self.candidate)

    def test_changed_runtime_and_redaction(self):
        with (
            replaced(self.directory / "runtime-8399.sha256", "d" * 64, "f" * 64),
            replaced(self.directory / "summary.json", "d" * 64, "f" * 64),
            self.assertRaisesRegex(ValueError, "Unmatched"),
        ):
            hp.report(self.candidate, self.reference)
        with replaced(
            self.directory / "metrics/rank-00000.jsonl",
            '"world_size": 16',
            '"world_size": 8',
        ):
            proc = self.cli()
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(proc.stdout)
            self.assertNotIn("private", proc.stderr)
            self.assertNotIn(str(self.candidate), proc.stderr)

    def test_power_limits_are_all_or_none(self):
        folder = self.candidate / "observations/placement"
        path = folder / "gpu-00015.json"
        token = '"limit_w": 110'
        for indices in (slice(1), slice(19, 24, 2), slice(-1, None), slice(None)):
            record = hp.read(path)
            for row in record["samples"][indices]:
                del row["limit_w"]
            with (
                self.subTest(indices=indices),
                replaced(path, path.read_text(), json.dumps(record)),
                self.assertRaisesRegex(ValueError, "Incomplete power limits"),
            ):
                hp.report(self.candidate)
        with (
            replaced(path, token, '"limit_w": 0'),
            self.assertRaisesRegex(ValueError, "Invalid power limits"),
        ):
            hp.report(self.candidate)
        with ExitStack() as edits:
            for path in folder.glob("gpu-*.json"):
                text = path.read_text()
                edits.enter_context(
                    replaced(path, text, text.replace(", " + token, ""))
                )
            result = hp.report(self.candidate)["candidate"]["power"]
            self.assertNotIn("mean_limit_fraction", result)
            self.assertEqual(result["samples"], 16 * 90)

    def test_changed_ordered_inputs_and_lr(self):
        for field, before, after in (
            ("lr", "0.0003", "0.0002"),
            ("recycles", "0", "2"),
        ):
            with self.subTest(field=field), ExitStack() as edits:
                for path in (self.directory / "metrics").glob("*.jsonl"):
                    edits.enter_context(
                        replaced(path, f'"{field}": {before}', f'"{field}": {after}')
                    )
                path = self.directory / "summary.json"
                # Refresh the receipt so the edited continuation passes on
                # its own. Only the comparison can catch the changed draw.
                edits.enter_context(
                    replaced(
                        path,
                        path.read_text(),
                        json.dumps(hp.load_run(self.directory)[0]),
                    )
                )
                with self.assertRaisesRegex(ValueError, "Unmatched"):
                    hp.report(self.candidate, self.reference)


if __name__ == "__main__":
    unittest.main()
