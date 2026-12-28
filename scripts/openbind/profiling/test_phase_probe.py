"""Dry rehearsal and synthetic 44-update comparison against a full stack run."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import phase_energy, rerun, suite
from scripts.openbind.profiling.test_compile_chunk import receipts
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_phase_clock import example
from scripts.openbind.profiling.test_phase_energy import observer
from scripts.openbind.profiling.test_stack_prefix import metrics


class PhaseProbeTest(unittest.TestCase):
    nodes, per_node = 1, 8

    @staticmethod
    def clock(rank):
        return example()

    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--candidate-phases",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
    ]

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = cls.stage = Path(tmp.name)
        root = cls.root = stage / "profiling/trial"
        root.mkdir(parents=True)
        result = subprocess.run(cls.command, capture_output=True, text=True, check=True)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        rerun.validate_phase_probe(plan)
        # Inspect the generated job, with run_pair's local scheduler stub.
        staged = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            candidate_name="stack-compile",
            experiment="stack-compile",
            shared_prefetch=8,
            candidate_phases=True,
            threaded_receive="--threaded-receive" in cls.command,
            phase_kernels="--phase-kernels" in cls.command,
            slot_window="--slot-window" in cls.command,
            aux_queue="--aux-queue" in cls.command,
        )
        plan["manifests"] = staged["manifests"]
        cls.plan = plan
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-phases").read_text().strip()
        )
        job = (attempt / "job").read_text()
        cls.prefix = job[
            job.index("audit=AUDIT_$crop") : job.index(
                'touch "$ATTEMPT/partial-verified"'
            )
        ]
        assert "srun" not in cls.prefix and "sbatch" not in cls.prefix

        ref = cls.ref = stage / rerun.PHASE_PROBE_REFERENCE
        run = cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        observation = cls.obs = root / "observations/candidate-phases"
        audit = stage / "audit-8050"
        parent = stage / "runs/parent-cueq-384-8051"
        for path in (
            audit,
            observation,
            ref,
            parent,
            stage / "env",
            stage / "bin",
            ref.parents[1] / "preflight",
        ):
            path.mkdir(parents=True)
        (stage / "bin/python").symlink_to(sys.executable)
        cls.env = dict(
            PATH=f"{stage / 'bin'}:{os.environ['PATH']}",
            STAGE=str(stage),
            PYTHONPATH=str(root / "candidate/src"),
            PYTHONDONTWRITEBYTECODE="1",
            PAIR_ROOT=str(root),
            ATTEMPT=str(attempt),
            crop="768",
            run=str(run),
            AUDIT_768=audit.name,
            OF3_AUDIT_RANKS="8",
            OF3_NODES=str(cls.nodes),
            OF3_PER_NODE=str(cls.per_node),
            SLURM_JOB_NUM_NODES=str(cls.nodes),
            SLURM_NTASKS="8",
            OF3_TRAIN_SEED="42",
            OF3_PROBE_REFERENCE=rerun.PHASE_PROBE_REFERENCE,
            PARENT=parent.name,
            RUN_KEY="candidate-phases",
            ARM="turbo",
            MODE="markers",
            OF3_TRIANGLE_BACKEND="turbo",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            RUNTIME="8399",
            OF3_OBSERVE=str(observation),
            OF3_OUTER_ONLY="1",
            SLURM_JOB_ID="100",
            DETAIL_RANK="0",
            FIRST="232",
            LAST="238",
            STOP="244",
        )
        (ref.parents[1] / "preflight/core").write_bytes(
            (root / "candidate/preflight/core").read_bytes()
        )
        write(parent / "verified.json", dict(sha256="a" * 64))
        write(
            ref / "verified.json", dict(global_step=400, next_epoch=2, sha256="e" * 64)
        )
        runtime = "runtime-8399.sha256"
        (stage / "env" / runtime).write_text("d" * 64)
        for folder in (ref, run):
            (folder / "metrics").mkdir(parents=True)
            (folder / runtime).write_text("d" * 64)
            config = folder / "runner.yaml"
            nodes, per_node = (1, 8) if folder == ref else (cls.nodes, cls.per_node)
            config.write_text(
                f"experiment_settings:\n  seed: 42\n  output_dir: {folder}\n"
                f"pl_trainer_args:\n  devices: {per_node}\n  num_nodes: {nodes}\n"
            )
            (folder / "inputs.sha256").write_text(
                f"{rerun.sha(config)}  runner.yaml\n"
                f"{'a' * 64}  parent/checkpoints/last.ckpt\n"
                f"{'b' * 64}  pilot.sha256\n"
                f"{'c' * 64}  dispatch.py\n"
            )
            write(
                folder / "dispatch.json",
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
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={rank} workers=1 depth=8 persistent=False\n"
                for rank in range(8)
            )
        )
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("244")
            if "kernel_window_sha256" in plan and rank == 0:
                for suffix in ("sqlite", "nsys-rep"):
                    (out / f"window.{suffix}").write_bytes(b"fixture")
            if "receiver_sha256" in plan:
                from scripts.openbind.profiling import test_queue_thread

                write(
                    out / "receiver.json",
                    dict(
                        rank=rank,
                        deliveries=test_queue_thread.example(),
                        resources=[
                            dict(
                                step=step,
                                fds=500,
                                fd_limit=70000,
                                shared_total=2**38,
                                shared_free=2**37,
                                peak_kib=12000,
                            )
                            for step in (201, 220, 244)
                        ],
                    ),
                )
            metrics(rank, audit, ref, run, True)
            name = f"rank-{rank:05d}.jsonl"
            partial = run / "metrics" / (name + ".partial")
            start = json.loads(partial.read_text().splitlines()[0])
            saved = ref / "metrics" / name
            rows = [json.loads(line) for line in saved.read_text().splitlines()]
            rows[0] = dict(start, device_assignment=f"{rank:064x}")
            for row in rows[1:-2]:
                row["seconds"] = 1.0
                row["peak_allocated_bytes"] = 20 * 2**30
                row["peak_reserved_bytes"] = 24 * 2**30
            if "slot_window_sha256" in plan:
                from scripts.openbind.profiling import (
                    test_slot_collectives,
                    test_tpf_slot_observer,
                )

                proofs = []
                for row in rows[1:-2]:
                    row["peak_allocated_bytes"] = 56 * 2**30
                    row["peak_reserved_bytes"] = 60 * 2**30
                    if row["step"] <= 244:
                        proofs.append(
                            dict(
                                step=row["step"],
                                rank=rank,
                                proof=test_tpf_slot_observer.example(),
                                collectives=test_slot_collectives.example(),
                            )
                        )
                write(out / "slot-window-checks.json", proofs)
            saved.write_text("".join(json.dumps(row) + "\n" for row in rows))
            partial.write_text(
                "".join(json.dumps(row) + "\n" for row in [start, *rows[1:45]])
            )
            name = f"chunk-{rank:05d}.json"
            chunks = [dict(row, rank=rank) for row in receipts(False)]
            write(ref / name, chunks)
            write(run / name, chunks[:44])
            write(observation / f"phase-{rank:05d}.json", cls.clock(rank))
            node, local = divmod(rank, cls.per_node)
            write(
                observation / f"gpu-{rank:05d}.json",
                dict(observer(rank), node=node, local=local),
            )

    def test_anonymous_summary(self):
        marker = self.attempt / "partial-verified"
        run = self.attempt / "run"
        run.write_text(str(self.run_dir))
        write(
            self.attempt / "prefix.json",
            dict(first=201, last=244, ranks=8, matched=352),
        )
        with self.assertRaises(ValueError):
            phase_energy.extract(self.root, 100)
        marker.touch()
        try:
            result = phase_energy.extract(self.root, 100)
            self.assertEqual(result["rank_updates"], 192)
            self.assertEqual(result["compiled_calls"], 11264)
            if "receiver_sha256" in self.plan:
                data = result["receiver"]
                self.assertEqual(data["timed"]["deliveries"], 192)
                self.assertEqual(data["timed"]["ready"], 96)
                self.assertEqual(data["min_free_shm_gib"], 128)
            else:
                self.assertNotIn("receiver", result)
            self.assertEqual(result["nodes"], self.nodes)
            self.assertEqual(result["per_node"], self.per_node)
            self.assertEqual(len(result["sync_windows"]), 24 * self.nodes)
            for rank in result["ranks"]:
                self.assertEqual(rank["peaks"], rank["reference_peaks"])
                if "slot_window_sha256" in self.plan:
                    self.assertEqual(rank["peaks"]["allocated_201_gib"], 56)
                    self.assertEqual(rank["peaks"]["reserved_244_gib"], 60)
                    self.assertEqual(
                        sum(r["verified_slots"] for r in result["slot_memory"]), 11264
                    )
                else:
                    self.assertEqual(rank["peaks"]["allocated_201_gib"], 20)
                    self.assertEqual(rank["peaks"]["reserved_244_gib"], 24)
                    self.assertNotIn("slot_memory", result)
            self.assertAlmostEqual(result["total"]["watts"], 500.0)
            encoded = json.dumps(result)
            self.assertNotIn(str(self.stage), encoded)
            self.assertNotIn(f"{8:064x}", encoded)
            for path, old, new in [
                (self.attempt / "prefix.json", '"matched": 352', '"matched": 351'),
                (
                    self.run_dir / "metrics/rank-00000.jsonl.partial",
                    '"seconds": 1.0',
                    '"seconds": 0.0',
                ),
                (
                    self.run_dir / "metrics/rank-00000.jsonl.partial",
                    f"{8:064x}",
                    f"{22:064x}",
                ),
            ]:
                with (
                    self.subTest(path=path),
                    replaced(path, old, new),
                    self.assertRaises(ValueError),
                ):
                    phase_energy.extract(self.root, 100)
        finally:
            marker.unlink()

    def shell(self, script, **extra):
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-euc", script],
            cwd=self.stage,
            env=dict(self.env, **extra),
            text=True,
            capture_output=True,
        )

    def test_scope(self):
        for changes in (
            dict(profiles=[]),
            dict(observe=False),
            dict(expected_calls=[]),
            dict(phase_probe_reference=rerun.GRAPH_PROBE_REFERENCE),
            dict(shared_prefetch=12),
            dict(nodes=2, per_node=8),
            dict(nodes=1, per_node=4),
            dict(nodes=4, per_node=2),
            dict(nodes=float(self.nodes)),
            dict(stop=205),
            dict(jobs=self.plan["jobs"] * 2),
            dict(chunk_dispatch_sha256=rerun.CHUNK_HOOKS),
            dict(manifests={}),
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                rerun.validate_phase_probe(self.plan | changes)
        for flags in (
            ["--candidate-smoke"],
            ["--candidate-markers"],
            ["--profile"],
            ["--crop", "640"],
            ["--experiment", "loss-compile"],
            ["--candidate-backend", "cueq"],
            ["--node", "worker-0,worker-1", "--per-node", "8"],
            ["--node", "worker-0", "--per-node", "4"],
            ["--node", "worker-0,worker-0", "--per-node", "4"],
            ["--node", "auto,worker-1", "--per-node", "4"],
            ["--parent-job", "8051", "--audit-job", "8050"],
            ["--train-seed", "43"],
            ["--pairs", "2"],
            ["--shared-prefetch", "12"],
            ["--shared-readinto"],
            ["--expect-call", "invalid"],
        ):
            with self.subTest(flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_job(self):
        self.assertEqual(
            (self.attempt / "config").read_text().strip(),
            "turbo 768 markers 232 238 244 0",
        )
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text(), "candidate candidate-phases 100\n"
        )
        (call,) = (submission / "commands").read_text().splitlines()
        self.assertIn(f"-N{self.nodes} -n8 --ntasks-per-node={self.per_node}", call)
        self.assertIn(f"--gres=gpu:nvidia_h100_80gb_hbm3:{self.per_node}", call)
        self.assertIn("-t 00:25:00", call)
        for side in ("baseline", "candidate"):
            self.assertIn(
                "  scripts/openbind/profiling/phase_clock.py\n",
                (self.root / side / "preflight/helpers").read_text(),
            )
        self.assertTrue((self.attempt / "tools/phase_clock.py").is_file())

    def test_archive(self):
        snippet = rerun.graph_probe_check(self.plan)
        result = self.shell(snippet)
        self.assertEqual(result.returncode, 0, result.stderr)
        for file, before, after in (
            (self.ref / "verified.json", '"global_step": 400', '"global_step": 399'),
            (self.ref / "runtime-8399.sha256", "d", "a"),
            (self.ref / "inputs.sha256", "a" * 64, "b" * 64),
            (self.ref.parents[1] / "preflight/core", "  ", "   "),
        ):
            with self.subTest(file=file), replaced(file, before, after):
                self.assertNotEqual(self.shell(snippet).returncode, 0)

    def test_runner_config(self):
        for folder, count, per in (
            (self.run_dir, self.nodes, self.per_node),
            (self.ref, 1, 8),
        ):
            config = folder / "runner.yaml"
            digest = rerun.sha(config)
            for before, after in (
                (f"  output_dir: {folder}", "  output_dir: other"),
                (f"  devices: {per}", f"  devices: {12 - per}"),
                (f"  num_nodes: {count}", f"  num_nodes: {3 - count}"),
                ("  seed: 42", "  seed: 43"),
                ("pl_trainer_args:", f"pl_trainer_args:\n  devices: {per}"),
            ):
                # Provide the new file digest to exercise the config comparison.
                with (
                    self.subTest(folder=folder, before=before),
                    replaced(config, before, after),
                    replaced(folder / "inputs.sha256", digest, rerun.sha(config)),
                ):
                    self.assertNotEqual(self.shell(self.prefix).returncode, 0)

    def test_prefix(self):
        result = self.shell(self.prefix)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads((self.attempt / "prefix.json").read_text()),
            dict(first=201, last=244, ranks=8, matched=352),
        )
        run, ref = self.run_dir, self.ref
        trace = run / "metrics/rank-00007.jsonl.partial"
        for file, before, after in (
            (run / "chunk-00007.json", '"height": 732', '"height": 733'),
            (run / "chunk-00007.json", '"graphs": 1', '"graphs": true'),
            (ref / "chunk-00000.json", '"step": 400', '"step": 399'),
            (ref / "dispatch.json", "360", "359"),
            (run / "dispatch.json", "468", "467"),
            (run / "inputs.sha256", "c" * 64, "d" * 64),
            (run / "runtime-8399.sha256", "d", "a"),
            (trace, '"step": 244', '"step": 245'),
            (trace, '"recycles": 1', '"recycles": 2'),
            (trace, '"lr": 0.01', '"lr": 0.02'),
            (trace, '"finite": true', '"finite": false'),
            (trace, '"turbo_backend": "turbo"', '"turbo_backend": null'),
            (ref / "metrics/rank-00000.jsonl", '"batch_idx": 199', '"batch_idx": 198'),
            (self.attempt / "job.log", "rank=7", "rank=6"),
            (self.obs / "gpu-00007.json", f"{15:064x}", f"{8:064x}"),
            (self.obs / "gpu-00007.json", f'"node": {self.nodes - 1}', '"node": 2'),
            (
                self.obs / "gpu-00007.json",
                f'"local": {self.per_node - 1}',
                '"local": 0',
            ),
            (self.obs / "gpu-00000.json", '"local": 0', '"local": false'),
            (ref / "metrics/rank-00007.jsonl", f"{7:064x}", f"{0:064x}"),
            (self.obs / "phase-00007.json", json.dumps(self.clock(7)), ""),
        ):
            with self.subTest(file=file, before=before), replaced(file, before, after):
                self.assertNotEqual(self.shell(self.prefix).returncode, 0)
        for change in (
            dict(OF3_OUTER_ONLY="0"),
            dict(OF3_PER_NODE=str(12 - self.per_node)),
            dict(SLURM_JOB_NUM_NODES=str(3 - self.nodes)),
            dict(SLURM_NTASKS="16"),
            dict(OF3_REPLAY="candidate-1"),
            dict(STOP="205"),
            dict(OF3_OBSERVE="other"),
        ):
            with self.subTest(change):
                self.assertNotEqual(self.shell(self.prefix, **change).returncode, 0)


class SlotPhaseProbeTest(PhaseProbeTest):
    command = [*PhaseProbeTest.command, "--slot-window"]

    def test_window_scope(self):
        for flag in ("--threaded-receive", "--phase-kernels", "--slot-check"):
            with self.subTest(flag=flag):
                rc = subprocess.run(
                    [*self.command, flag], capture_output=True
                ).returncode
                self.assertEqual(rc, 2)
        for changes in (
            dict(nodes=2, per_node=4),
            dict(slot_window_sha256="a" * 64),
            dict(slot_collectives_sha256="b" * 64),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(kernel_window_sha256=rerun.KERNEL_WINDOW_SHA256),
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                rerun.validate_phase_probe(self.plan | changes)

    def test_every_rank_and_step(self):
        rows = suite.slot_window_proofs(self.plan, self.attempt, self.run_dir)
        self.assertEqual(sum(r["reductions"] for r in rows), 1056)
        path = self.attempt / "rank-7/slot-window-checks.json"
        for before, after in (
            ('"step": 244', '"step": 245'),
            ('"rank": 7', '"rank": true'),
            ('"recycles": 1', '"recycles": 2'),
            ('"reductions": 3', '"reductions": 2'),
            ('"verified_lse": 32', '"verified_lse": 31'),
            ('"alloc_retries": 0', '"alloc_retries": 1'),
        ):
            with self.subTest(field=before), replaced(path, before, after):
                self.assertNotEqual(self.shell(self.prefix).returncode, 0)


class KernelPhaseProbeTest(PhaseProbeTest):
    command = [*PhaseProbeTest.command, "--phase-kernels"]

    def test_single_capture(self):
        source = self.attempt / "tools/kernel_window.py"
        self.assertEqual(self.plan["kernel_window_sha256"], rerun.sha(source))
        script = (self.attempt / "tools/rank.sh").read_text()
        self.assertEqual(script.count("nsys profile --trace=cuda,nvtx "), 1)
        for changes in (
            dict(kernel_window_sha256="0" * 64),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(nodes=2, per_node=4),
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                rerun.validate_phase_probe(self.plan | changes)
        sql = self.attempt / "rank-0/window.sqlite"
        with replaced(sql, "fixture", ""):
            self.assertNotEqual(self.shell(self.prefix).returncode, 0)
        for extra in (
            ["--threaded-receive"],
            ["--per-node", "4", "--node", "worker-1,worker-2"],
        ):
            args = self.command + extra
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)


class ReceiverPhaseProbeTest(PhaseProbeTest):
    command = [*PhaseProbeTest.command, "--threaded-receive"]

    def test_receiver_integrity(self):
        f = self.attempt / "rank-7/receiver.json"
        for a, b in (
            ('"rank": 7', '"rank": 6'),
            ('"ordinal": 44', '"ordinal": 43'),
            ('"threaded": true', '"threaded": false'),
            ('"fds": 500', '"fds": 70000'),
        ):
            with self.subTest(a=a), replaced(f, a, b):
                self.assertNotEqual(self.shell(self.prefix).returncode, 0)
        for x in (dict(nodes=2, per_node=4), dict(receiver_sha256="e" * 64)):
            with self.assertRaises(ValueError):
                rerun.validate_phase_probe(self.plan | x)


class AuxiliaryProbeTest(ReceiverPhaseProbeTest):
    command = [*ReceiverPhaseProbeTest.command, "--aux-queue"]

    @staticmethod
    def clock(rank):
        from scripts.openbind.profiling.test_aux_queue_clock import example

        return example(rank)

    def test_auxiliary_scope(self):
        tools = self.attempt / "tools"
        self.assertEqual(
            rerun.sha(tools / "aux_queue_clock.py"), self.plan["aux_queue_sha256"]
        )
        self.assertTrue((tools / "phase_energy.py").is_file())
        for changes in (
            dict(aux_queue_sha256="0" * 64),
            dict(receiver_sha256=rerun.PREFIX_RECEIVER_SHA256),
            dict(slot_window_sha256=rerun.SLOT_OBSERVER),
        ):
            with self.assertRaises(ValueError):
                rerun.validate_phase_probe(self.plan | changes)
        invalid = [arg for arg in self.command if arg != "--threaded-receive"]
        self.assertEqual(subprocess.run(invalid, capture_output=True).returncode, 2)
        path = self.obs / "phase-00006.json"
        with replaced(path, '"aux_embedding"', '"sample_diffusion"'):
            self.assertNotEqual(self.shell(self.prefix).returncode, 0)


class SplitPhaseProbeTest(PhaseProbeTest):
    nodes, per_node = 2, 4
    command = [
        *PhaseProbeTest.command,
        "--node",
        "worker-0,worker-1",
        "--per-node",
        "4",
    ]

    def test_explicit_nodes(self):
        # The dry scheduler substitutes "dry" for both hosts. Exercise the
        # launcher's actual host guard in isolation, before any job commands.
        source = (self.attempt / "tools/launch.sh").read_text()
        check = source[source.index('case "$OF3_NODES:$OF3_PER_NODE"') :]
        check = check[: check.index("esac") + 4]
        self.assertEqual(self.shell(check, node="worker-0,worker-1").returncode, 0)
        for node in ("dry", "worker-0", "worker-0,worker-0", "worker-0,auto", "a,b,c"):
            with self.subTest(node=node):
                self.assertNotEqual(self.shell(check, node=node).returncode, 0)

    def test_split_is_phase_only(self):
        calls = json.loads((self.ref / "dispatch.json").read_text())
        for mode in ("--candidate-smoke", "--matched-screen"):
            args = self.command.copy()
            args[args.index("--candidate-phases")] = mode
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
        for changes in (dict(case="suite"), dict(case="candidate-smoke")):
            plan = self.plan | changes
            with self.assertRaises(ValueError):
                suite.check_hybrid(plan, "candidate", calls)
            with self.assertRaises(ValueError):
                suite.check_chunks(plan, "candidate", calls, self.ref)
        with self.assertRaises(ValueError):
            suite.check_hybrid(self.plan, "turbo", calls)
        with self.assertRaises(ValueError):
            suite.check_chunks(self.plan, "candidate", calls, self.ref, smoke=True)
