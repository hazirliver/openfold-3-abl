"""Synthetic S01 comparisons and graph-loop prefixes against isolated snapshots."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import graph_depth as gd
from scripts.openbind.profiling import hopper_tails, prefetch_report, rerun, suite
from scripts.openbind.summarize import load_run


def write(path, data):
    path.write_text(json.dumps(data))


@contextmanager
def replaced(path, before, after):
    text = path.read_text()
    assert before in text
    try:
        path.write_text(text.replace(before, after, 1))
        yield
    finally:
        path.write_text(text)


def fixture(base, key, job, depth, world=8):
    attempt = base / f"cueq-384-off.job{job}"
    attempt.mkdir()
    (base / "plan").mkdir(exist_ok=True)
    (base / "plan" / key).write_text(str(attempt))
    run = base / "runs" / f"compare-cueq-384-{job}"
    (run / "metrics").mkdir(parents=True)
    (attempt / "id").write_text(job)
    (attempt / "run").write_text(str(run))
    (attempt / "config").write_text("cueq 384 off 232 238 400 0")
    (attempt / "verified").touch()
    (attempt / "job.log").write_text(
        "".join(
            f"OF3_PREFETCH rank={r} workers=1 depth={depth} persistent=False\n"
            for r in range(world)
        )
    )
    (run / "runner.yaml").write_text(
        f"experiment_settings:\n  seed: 42\n  output_dir: {run}\n"
        "data_module_args:\n  data_seed: 42\n  num_workers: 1\n"
    )
    parent = "parent-native-384-8433" if world == 16 else "parent-cueq-384-8051"
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(run / 'runner.yaml')}  runner.yaml\n"
        f"{'a' * 64}  /{parent}/checkpoints/last.ckpt\n"
        f"{'b' * 64}  pilot.sha256\n{'c' * 64}  metrics.py\n"
    )
    (run / "runtime-8399.sha256").write_text("d" * 64)
    write(
        run / "dispatch.json",
        {
            gd.CLIP: 1,
            gd.GRAPH: 20,
            "_cueq_triangle_attn": 376,
            "_cueq_triangle_mult": 328,
        },
    )
    write(
        run / "verified.json",
        dict(
            global_step=400,
            next_epoch=2,
            lr=0.01,
            model_entries=2,
            ema_entries=2,
            adam_slots=2,
            sha256=rerun.GRAPH_REFERENCE_SHA256 if job == "9007" else "e" * 64,
        ),
    )
    seconds = 5 if depth == 8 else 4
    draw = dict(
        tokens=384,
        valid_tokens=301,
        preferred_chain_or_interface=["A"],
        pdb_id=["example"],
        crop_sha256="f" * 64,
        recycles=1,
        components=dict(loss=1.0),
        grad_norm=1.0,
    )
    start = dict(
        event="start",
        world_size=world,
        step=200,
        epoch=1,
        requested_backends=dict(
            use_cueq_triangle_kernels=True,
            use_triton_triangle_kernels=False,
            use_deepspeed_evo_attention=False,
        ),
        diffusion_samples=32,
        device="H100",
        precision="bf16-mixed",
        matmul_precision="high",
        torch_version="2.10.0+cu128",
    )
    updates = [
        dict(
            event="update",
            step=i + 201,
            local_step=i + 1,
            epoch=1,
            seconds=seconds,
            finite=True,
            grad_norm=1.0,
            loss=1.0,
            lr=0.01,
            peak_allocated_bytes=123,
            microbatches=[dict(draw, batch_idx=i)],
        )
        for i in range(200)
    ]
    for rank in range(world):
        rows = [
            dict(start, device_assignment=f"{rank:064x}"),
            *updates,
            dict(
                event="epoch_end",
                step=400,
                epoch=1,
                timed_updates=180,
                timed_seconds=180 * seconds,
            ),
            dict(event="end", step=400),
        ]
        (run / f"metrics/rank-{rank:05d}.jsonl").write_text(
            "".join(json.dumps(dict(row, rank=rank)) + "\n" for row in rows)
        )
    summary = load_run(run)[0]
    write(run / "summary.json", summary)
    hashes = summary["input_hashes"].copy()
    del hashes["recycles"]
    hashes["valid_tokens"] = hashlib.sha256(
        json.dumps([[301] * world] * 200).encode()
    ).hexdigest()
    write(
        attempt / "audit.json",
        dict(
            audit="audit-test",
            epochs=[{}, dict(epoch=1, samples=200 * world, input_hashes=hashes)],
            matches=[dict(run=run.name, epoch=1, matched_samples=200 * world)],
        ),
    )
    return attempt, run


class GraphPrefixTest(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--candidate-smoke",
        "--candidate-backend",
        "cueq",
        "--turbo-runtime",
        "8399",
        "--experiment",
        "graph-loop",
        "--shared-readinto",
        "--shared-prefetch",
        "8",
        "--node",
        "worker-0,worker-1",
        "--parent-job",
        "8433",
        "--audit-job",
        "8431",
    ]

    def test_scope(self):
        result = subprocess.run(
            self.command, capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        rerun.validate_graph_prefix(plan)
        self.assertEqual(plan["graph_reference"], rerun.GRAPH_REFERENCE)
        self.assertEqual(plan["manifests"]["candidate/core"], gd.CORE["baseline"])
        self.assertIn("candidate candidate-smoke 100", result.stdout)
        for flags in (
            ["--per-node", "4"],
            ["--parent-job", "8051"],
            ["--audit-job", "8502"],
            ["--train-seed", "43"],
            ["--expandable"],
            ["--candidate-backend", "native"],
            ["--experiment", "group-index"],
            ["--node", "worker-0,worker-0"],
            ["--node", "auto,worker-1"],
            ["--crop", "640"],
            ["--shared-prefetch", "4"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def setup_stage(self, stage):
        # All transport and scheduler commands are local stubs, including the
        # two shell invocations for preflight and unpacking the snapshot.
        (stage / "bin").mkdir()
        (stage / "bin/python").symlink_to(sys.executable)
        for name, code in {
            "ssh": 'exec bash -c "${!#}"',
            "sinfo": "echo worker-0 h100:8; echo worker-1 h100:8",
            "sbatch": (
                'echo "$@" >> "$STAGE/calls"\n'
                'echo "$OF3_GRAPH_REFERENCE" > "$STAGE/control"\necho 100'
            ),
        }.items():
            exe = stage / "bin" / name
            exe.write_text("#!/bin/bash\nset -eu\n" + code + "\n")
            exe.chmod(0o700)
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        parent = stage / "runs/parent-native-384-8433"
        for name in (
            "env/runtime-8399.tar",
            "env/runtime-8399.sha256",
            "pilot.verified",
            "pilot.sha256",
            "pilot/train_pdb_subset.yaml",
            "runs/parent-native-384-8433/checkpoints/last.ckpt",
        ):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        (stage / "env/installed-8399.txt").write_text("turbopairformer==0.1.3.post1\n")
        (parent / "runner.yaml").write_text("data_seed: 42\n")
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        write(
            parent / "summary.json",
            dict(
                complete=True,
                finite=True,
                world_size=16,
                start_step=0,
                end_step=200,
                updates=200,
            ),
        )
        ref = stage / rerun.GRAPH_REFERENCE
        ref.parent.parent.mkdir(parents=True)
        _, run = fixture(ref.parent.parent, "candidate-1", "9007", 8, 16)
        self.assertEqual(run, ref)
        replay = parent / "replay/epoch-00001"
        replay.mkdir(parents=True)
        audit = stage / "audit-8431"
        audit.mkdir()
        for rank in range(16):
            (replay / f"rank-{rank:05d}.pt").write_text("replay")
            rows = [
                dict(
                    rank=rank,
                    epoch=i // 200,
                    batch_idx=i % 200,
                    datapoint_index=i,
                    pdb_id=["example"],
                    preferred_chain_or_interface=["A"],
                    tokens=384,
                    valid_tokens=301,
                    crop_sha256="f" * 64,
                )
                for i in range(400)
            ]
            (audit / f"rank-{rank:05d}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
        return ref

    def test_preflight_and_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            ref = self.setup_stage(stage)
            env = dict(os.environ, PATH=f"{stage}/bin:{os.environ['PATH']}")
            cmd = [
                *self.command,
                "--host",
                "fixture",
                "--stage",
                tmp,
                "--shared-prefetch",
                "12",
            ]
            for file, before, after in (
                (
                    ref / "metrics/rank-00015.jsonl",
                    '"batch_idx": 199',
                    '"batch_idx": 198',
                ),
                (ref / "inputs.sha256", "a" * 64, "b" * 64),
                (stage / "runs/parent-native-384-8433/runner.yaml", "42", "43"),
            ):
                with self.subTest(file=file), replaced(file, before, after):
                    result = subprocess.run(
                        [*cmd, "--check"], env=env, capture_output=True
                    )
                    self.assertIn(b"Remote preflight failed", result.stderr)
                    self.assertFalse((stage / "calls").exists())
            result = subprocess.run(
                [*cmd, "--submit"], env=env, text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (call,) = (stage / "calls").read_text().splitlines()
            self.assertIn("-N2 -n16 --ntasks-per-node=8", call)
            self.assertIn("-t 00:15:00", call)
            (root,) = set((stage / "profiling").glob("repeat-*")) - {ref.parents[2]}
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["manifests"]["candidate/core"], gd.CORE["candidate"])
            attempt = Path(
                (root / "candidate/plan/candidate-smoke").read_text().strip()
            )
            self.check_prefix(stage, ref, root, attempt)

    def check_prefix(self, stage, ref, root, attempt):
        run = root / "candidate/runs/test"
        (run / "metrics").mkdir(parents=True)
        (run / "dispatch.json").write_bytes((ref / "dispatch.json").read_bytes())
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=12 persistent=False\n"
                for r in range(16)
            )
        )
        for rank in range(16):
            path = attempt / f"rank-{rank}"
            path.mkdir()
            (path / "prefix").write_text("205")
            name = f"rank-{rank:05d}.jsonl"
            rows = (ref / "metrics" / name).read_text().splitlines()[:6]
            (run / "metrics" / (name + ".partial")).write_text("\n".join(rows))
            base = [dict(rank=rank, step=i, exact=1) for i in range(201, 206)]
            sizes = dict(parameters=4147, elements=368293788)
            disabled = 243 if rank == 15 else 0
            clips = [
                dict(
                    r,
                    **sizes,
                    reset=1,
                    active=4147 - disabled,
                    disabled=disabled,
                    missing=0,
                    clipped=0,
                )
                for r in base
            ]
            avg = [
                dict(
                    r, **sizes, reductions=3, samples=16, zero=0, sparse=243, full=3904
                )
                for r in base
            ]
            ema = [dict(r, fields=4890, updated=4890) for r in base]
            with patch.dict(os.environ, OF3_AUDIT_RANKS="16"):
                checks = suite.merge_loop_checks(clips, avg, ema)
            write(path / "update-checks.json", checks)
        with patch.dict(os.environ, OF3_AUDIT_RANKS="8"), self.assertRaises(ValueError):
            suite.merge_loop_checks(clips, avg, ema)
        job = (attempt / "job").read_text()
        snippet = job[
            job.index("audit=AUDIT_$crop") : job.index(
                'touch "$ATTEMPT/partial-verified"'
            )
        ]
        self.assertNotIn("srun", snippet)
        env = dict(
            PATH=f"{stage}/bin:{os.environ['PATH']}",
            STAGE=str(stage),
            PYTHONPATH=str(root / "candidate/src"),
            PYTHONDONTWRITEBYTECODE="1",
            PAIR_ROOT=str(root),
            ATTEMPT=str(attempt),
            run=str(run),
            crop="384",
            AUDIT_384="audit-8431",
            OF3_AUDIT_RANKS="16",
            OF3_GRAPH_REFERENCE=(stage / "control").read_text().strip(),
            PARENT="parent-native-384-8433",
            RUN_KEY="candidate-smoke",
            STOP="205",
        )

        def prefix():
            return subprocess.run(
                ["bash", "--noprofile", "--norc", "-euc", snippet],
                cwd=stage,
                env=env,
                capture_output=True,
            )

        result = prefix()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads((attempt / "prefix.json").read_text()),
            dict(first=201, last=205, ranks=16, matched=80),
        )
        last = attempt / "rank-15/update-checks.json"
        trace = run / "metrics/rank-00015.jsonl.partial"
        for file, before, after in (
            (last, '"samples": 16', '"samples": 8'),
            (last, '"sparse": 243, "full": 3904', '"sparse": 244, "full": 3903'),
            (last, '"updated": 4890', '"updated": 4889'),
            (trace, '"world_size": 16', '"world_size": 8'),
            (trace, '"lr": 0.01', '"lr": 0.02'),
            (run / "dispatch.json", "376", "375"),
            (attempt / "job.log", "rank=15", "rank=14"),
        ):
            with self.subTest(file=file, before=before), replaced(file, before, after):
                self.assertNotEqual(prefix().returncode, 0)


class GraphDepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name)
        plan = cls.plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            3,
            turbo_runtime=8399,
            experiment="prefetch-12",
            reference_prefetch=8,
            shared_graph_loop=True,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        cls.runs = {}
        ledger = []
        for i, (side, key, _) in enumerate(plan["jobs"], 1):
            ledger.append(f"{side} {key} {i}\n")
            cls.runs[i] = fixture(root / side, key, str(i), gd.DEPTHS[side])
        (root / "submission").mkdir()
        (root / "submission/ids").write_text("".join(ledger) + "analysis compare 7\n")

    def test_six_jobs_in_worker_snapshot(self):
        stage = self.root / "baseline/src"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(stage / "scripts/openbind/profiling/compare_runs.py"),
                str(self.root),
            ],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH=str(stage)),
            check=True,
        )
        report = prefetch_report.report(self.root, 12)
        self.assertTrue(report["shared_graph_loop"])
        self.assertFalse(report["provisional"])
        self.assertEqual(report["median_throughput_pct"], 25)
        self.assertEqual(len(report["pairs"]), 3)
        self.assertNotIn("diagnostic_233_237", report)

    def test_variation(self):
        groups = hopper_tails.variations(self.root)
        expected = {
            "baseline": [[1, 4], [1, 5], [4, 5]],
            "candidate": [[2, 3], [2, 6], [3, 6]],
            "matched": [[1, 2], [4, 3], [5, 6]],
        }
        for key, pairs in expected.items():
            self.assertEqual([r["jobs"] for r in groups[key]], pairs)
        self.assertEqual(len(groups["other"]), 6)
        self.assertTrue(
            all(
                r["mean_absolute_loss_delta"] == r["capped_delta"] == 0
                for rows in groups.values()
                for r in rows
            )
        )
        with self.assertRaises(ValueError):
            hopper_tails.variations(self.root, secondary=True)

    def test_reject_plan_changes(self):
        bad = dict(
            shared_graph_loop=1,
            experiment="graph-loop",
            reference_prefetch=4,
            reference="unknown",
            candidate_head="unknown",
            backend="turbo",
            shared_prefetch=8,
            shared_readinto=False,
            reader_sha256="0" * 64,
            observe=1,
            turbo_runtime=1,
            train_seed=43,
            profiles=[["candidate"]],
            nodes=2,
            per_node=4,
            jobs=self.plan["jobs"][::-1],
            changes={},
            expected_calls=[gd.GRAPH, gd.GRAPH],
        )
        for key, value in bad.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                gd.validate_plan({**self.plan, key: value})
        for key in self.plan["manifests"]:
            manifests = {**self.plan["manifests"], key: "0" * 64}
            with self.subTest(key=key), self.assertRaises(ValueError):
                gd.validate_plan(dict(self.plan, manifests=manifests))

    def test_sources_and_receipts(self):
        first, run = self.runs[1]
        changes = [
            (self.root / "candidate/preflight/helpers", "  ", "   "),
            (
                self.root / "baseline/src" / rerun.EXPERIMENTS["rollout-graph"],
                "_TokenReplay",
                "changed",
            ),
            (self.root / "submission/ids", "clean-1 2", "clean-1 1"),
            (first / "job.log", "depth=8", "depth=12"),
            (first / "audit.json", "1600", "1599"),
            (run / "dispatch.json", "20", "19"),
            (self.runs[6][1] / "dispatch.json", "rescale", "wrong"),
            (run / "verified.json", "400", "399"),
            (run / "summary.json", '"world_size": 8', '"world_size": 4'),
        ]
        for path, before, after in changes:
            with (
                self.subTest(path=path),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                gd.validate(self.root, self.plan)

    def test_two_matching_runs_can_still_drift_from_first_round(self):
        with ExitStack() as stack:
            for job in (3, 4):
                run = self.runs[job][1]
                for name in ("runtime-8399.sha256", "summary.json"):
                    stack.enter_context(replaced(run / name, "d" * 64, "a" * 64))
            with self.assertRaisesRegex(ValueError, "Unmatched devices"):
                gd.validate(self.root, self.plan)
