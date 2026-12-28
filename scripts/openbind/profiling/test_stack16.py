"""Offline two-node fixtures. No training, scheduler or CUDA imports."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, stack16
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_observations import sample
from scripts.openbind.profiling.test_stack_prefix import chunk_rows, grad_rows, layout
from scripts.openbind.summarize import load_run


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage_fixture(stage):
    """Build a 384-token parent and reference plus both independent CPU audits."""
    stage = Path(stage).resolve()
    parent = stage / "runs/parent-native-384-8433"
    ref = stage / rerun.GRAPH_REFERENCE
    ref.parent.parent.mkdir(parents=True)
    _, run = fixture(ref.parent.parent, "candidate-1", "9007", 8, 16)
    assert run == ref
    runtime = "runtime-8399.sha256"
    for path in (
        parent / "metrics",
        parent / "checkpoints",
        parent / "replay/epoch-00001",
        stage / "env",
        stage / "pilot",
        stage / "audit-8431",
        stage / "audit-8432",
    ):
        path.mkdir(parents=True, exist_ok=True)
    for key in ("pilot.sha256", "pilot.verified", "pilot/train_pdb_subset.yaml"):
        (stage / key).write_text("fixture")
    (stage / "env/runtime-8399.tar").write_text("fixture")
    (stage / "env/installed-8399.txt").write_text("turbopairformer==0.1.3.post1\n")
    (stage / "env" / runtime).write_bytes((ref / runtime).read_bytes())
    (parent / runtime).write_bytes((ref / runtime).read_bytes())
    (parent / "checkpoints/last.ckpt").write_text("fixture")
    (parent / "runner.yaml").write_text("data_seed: 42\n")
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    for rank in range(16):
        name = f"rank-{rank:05d}.jsonl"
        (parent / f"replay/epoch-00001/rank-{rank:05d}.pt").write_text("fixture")
        rows = [
            json.loads(r) for r in (ref / "metrics" / name).read_text().splitlines()
        ]
        for row in rows:
            row["step"] -= 200
            row["epoch"] = 0
        lines(parent / "metrics" / name, rows)
        for audit, crop in ((8431, 384), (8432, 768)):
            lines(
                stage / f"audit-{audit}" / name,
                (
                    dict(
                        rank=rank,
                        epoch=i // 200,
                        batch_idx=i % 200,
                        datapoint_index=16 * i + rank,
                        pdb_id=["example"],
                        preferred_chain_or_interface=["A"],
                        tokens=crop,
                        valid_tokens=301 if crop == 384 else 600,
                        crop_sha256=("f" if crop == 384 else "b") * 64,
                    )
                    for i in range(400)
                ),
            )
    write(parent / "summary.json", load_run(parent)[0])
    return ref


def campaign_fixture(stage, job, prior=None):
    smoke = prior is None
    root = stage / f"profiling/repeat-{job:08d}"
    root.mkdir()
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        crop=768,
        candidate="turbo",
        turbo_runtime=8399,
        experiment="stack-compile",
        candidate_name="stack-compile",
        shared_prefetch=8,
        stack16=True,
    )
    for k in ("arms", "seeds", "pairs"):
        del plan[k]
    key = "candidate-smoke" if smoke else "candidate-scale"
    mode = "markers" if smoke else "off"
    plan.update(
        case=key,
        jobs=[["candidate", key, mode]],
        backend="turbo",
        nodes=2,
        per_node=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8432,
    )
    if smoke:
        plan.update(first=203, last=203, stop=205)
    else:
        plan.update(
            observe=1, stop=400, stack16_smoke_reference=str(prior.relative_to(stage))
        )
    rerun.validate_stack16(plan)
    write(root / "plan.json", plan)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(f"candidate {key} {job}\n")
    base = root / "candidate"
    folder = base / f"turbo-768-{mode}.job00001"
    run = base / f"runs/compare-turbo-768-{job}"
    obs = root / "observations" / key
    folder.mkdir()
    (base / "plan").mkdir()
    (base / "plan" / key).write_text(str(folder))
    (run / "metrics").mkdir(parents=True)
    (folder / "id").write_text(str(job))
    (folder / "run").write_text(str(run))
    (folder / "node").write_text("private,other")
    (folder / "config").write_text(
        "turbo 768 markers 202 204 205 0" if smoke else "turbo 768 off 232 238 400 0"
    )
    (folder / "job.log").write_text(
        "".join(
            f"OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
            for r in range(16)
        )
    )
    checkpoint = stage / "runs/parent-native-384-8433/checkpoints/last.ckpt"
    config = run / "runner.yaml"
    config.write_text(
        f"experiment_settings:\n  output_dir: {run}\n"
        f"  restart_checkpoint_path: {checkpoint}\n"
        "  seed: 42\ndata_module_args:\n  data_seed: 42\n  batch_size: 1\n"
        "  num_workers: 1\n  epoch_len: 3200\n"
        "pl_trainer_args:\n  num_nodes: 2\n  devices: 8\n"
    )
    hooks = [
        f"scripts/openbind/{k}.py"
        for k in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    ]
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(config)}  {config}\n{'a' * 64}  {checkpoint}\n"
        f"{rerun.sha(stage / 'pilot.sha256')}  {stage}/pilot.sha256\n"
        + "".join(f"{rerun.sha(base / 'src' / f)}  {f}\n" for f in hooks)
    )
    (run / stack16.RUNTIME).write_bytes((stage / "env" / stack16.RUNTIME).read_bytes())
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
    if smoke:
        write(folder / "prefix.json", dict(first=201, last=205, ranks=16, matched=80))
        (folder / "partial-verified").touch()
    else:
        obs.mkdir(parents=True)
        (folder / "verified").touch()
    for r in range(16):
        name = f"rank-{r:05d}.jsonl"
        path = stage / rerun.GRAPH_REFERENCE / "metrics" / name
        rows = [json.loads(row) for row in path.read_text().splitlines()]
        device = f"{job * 20 + r:064x}"
        rows[0].update(turbo_backend="turbo", device_assignment=device)
        rows[0]["requested_backends"]["use_cueq_triangle_kernels"] = False
        for row in rows[1:-2]:
            row.update(seconds=2, peak_reserved_bytes=456)
            row["microbatches"][0].update(
                tokens=768, valid_tokens=600, crop_sha256="b" * 64
            )
        rows[-2]["timed_seconds"] = 360
        write(run / f"chunk-{r:05d}.json", [dict(c, rank=r) for c in chunk_rows(smoke)])
        if smoke:
            end = dict(event="error", rank=r, exception="PrefixComplete")
            lines(run / f"metrics/{name}.partial", [*rows[:6], end])
            out = folder / f"rank-{r}"
            out.mkdir()
            (out / "prefix").write_text("205")
            if not r:
                write(out / "pair-layout.json", layout())
            write(
                out / "update-checks.json",
                [dict(row, rank=r, crop=768) for row in grad_rows()],
            )
        else:
            lines(run / "metrics" / name, rows)
            offset = 100000 * (r // 8)
            write(
                obs / f"gpu-{r:05d}.json",
                dict(
                    rank=r,
                    node=r // 8,
                    local=r % 8,
                    device=device,
                    job=str(job),
                    bounds=[[200 + i, offset + 2 + 2 * i] for i in range(201)],
                    samples=[
                        dict(
                            sample(t),
                            t=offset + t,
                            limit_w=700,
                            watts=640,
                            gpu=100,
                            mj=t * 630000,
                        )
                        for t in range(1, 405, 2)
                    ],
                ),
            )
    if not smoke:
        write(run / "summary.json", load_run(run)[0])
        write(
            run / "verified.json",
            dict(
                global_step=400,
                next_epoch=2,
                sha256="e" * 64,
                model_entries=4890,
                ema_entries=4890,
                adam_slots=4147,
                lr=0.01,
                online_delta=dict(trunk_max_abs=1.0),
                ema_delta=dict(trunk_max_abs=0.1),
            ),
        )
        write(
            folder / "audit.json",
            dict(
                audit="audit-8432",
                epochs=stack16.schedule(stage)[1],
                matches=[dict(run=run.name, epoch=1, matched_samples=3200)],
            ),
        )
    return root, folder, run


class TestStack16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = cls.stage = Path(tmp.name).resolve()
        cls.ref = stage_fixture(stage)
        cls.smoke, cls.attempt, cls.prefix = campaign_fixture(stage, 9410)
        cls.clean, cls.folder, cls.run_dir = campaign_fixture(stage, 9411, cls.prefix)

    def stdin(self, root, job):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", str(job)],
            cwd=root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(stack16.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_staged_reader(self):
        for root, job in ((self.smoke, 9410), (self.clean, 9411)):
            result = self.stdin(root, job)
            self.assertEqual(result.returncode, 0, result.stderr)
            for value in ("example", "sha256", "private", "speedup", str(self.stage)):
                self.assertNotIn(value, result.stdout)
            q = json.loads(result.stdout)
            self.assertEqual(q["ranks"], 16)
            self.assertEqual(q["cross_crop_identities"], 6400)
            self.assertEqual(q["peak_reserved_bytes"], 456)
            self.assertEqual(q["compiled_calls"], 2560 if job == 9410 else 102400)
            if job == 9410:
                self.assertEqual(q["matched_samples"], 80)
                self.assertEqual(q["backward_checks"], 12480)
                self.assertEqual(q["chunk_checks"], 80)
                self.assertNotIn("seconds_per_update", q)
            else:
                self.assertEqual(q["matched_samples"], 3200)
                self.assertEqual(q["matched_prefix_heights"], 80)
                self.assertEqual(q["valid_tokens_per_second"], 4800)
                self.assertEqual(q["power"]["updates_near"], 2880)
                self.assertEqual(len(q["node_telemetry"]), 2)
                self.assertAlmostEqual(q["power"]["mean_counter_w"], 630)

    def test_schedule_must_match_both_epochs_and_different_crops(self):
        a = self.stage / "audit-8432/rank-00015.jsonl"
        parent = self.stage / stack16.PARENT
        for path, before, after in (
            (a, '"datapoint_index": 6399', '"datapoint_index": 6400'),
            (a, '"tokens": 768', '"tokens": 384'),
            (a, '"example"', '"other"'),
            (parent / stack16.RUNTIME, "d" * 64, "c" * 64),
            (
                parent / "metrics/rank-00015.jsonl",
                '"valid_tokens": 301',
                '"valid_tokens": 302',
            ),
            (self.ref / "verified.json", rerun.GRAPH_REFERENCE_SHA256, "e" * 64),
            (self.ref / "metrics/rank-00015.jsonl", '"recycles": 1', '"recycles": 2'),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                stack16.schedule(self.stage)

    def test_smoke(self):
        trace = self.prefix / "metrics/rank-00015.jsonl.partial"
        for path, before, after in (
            (trace, '"PrefixComplete"', '"RuntimeError"'),
            (trace, '"lr": 0.01', '"lr": 0.02'),
            (trace, '"valid_tokens": 600', '"valid_tokens": 599'),
            (trace, '"recycles": 1', '"recycles": 0'),
            (
                self.attempt / "rank-15/update-checks.json",
                '"calls": 156',
                '"calls": 155',
            ),
            (
                self.prefix / "chunk-00015.json",
                '"rng_equal": true',
                '"rng_equal": false',
            ),
            (
                self.prefix / "dispatch.json",
                '"turbo_attention": 360',
                '"turbo_attention": 359',
            ),
            (self.prefix / "inputs.sha256", "8433", "8051"),
            (self.smoke / "candidate.patch", "diff", "DIFF"),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                stack16.extract(self.smoke, 9410)

    def test_clean(self):
        sensor = self.clean / "observations/candidate-scale/gpu-00015.json"
        for path, before, after in (
            (sensor, '"limit_w": 700', '"limit_w": 699'),
            (sensor, '"node": 1', '"node": 0'),
            (sensor, "[220, 100042]", "[220, 100043]"),
            (
                self.folder / "audit.json",
                '"matched_samples": 3200',
                '"matched_samples": 1600',
            ),
            (
                self.run_dir / "verified.json",
                '"adam_slots": 4147',
                '"adam_slots": 4146',
            ),
            (self.run_dir / "chunk-00015.json", '"height": 615', '"height": 616'),
            (self.run_dir / "chunk-00015.json", '"step": 400', '"step": 399'),
            (
                self.run_dir / "metrics/rank-00015.jsonl",
                '"peak_reserved_bytes": 456',
                '"peak_reserved_bytes": 0',
            ),
        ):
            with (
                self.subTest(before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                stack16.extract(self.clean, 9411)

    def test_redacted_failure(self):
        result = self.stdin(self.clean, 9410)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn(str(self.stage), result.stderr)
