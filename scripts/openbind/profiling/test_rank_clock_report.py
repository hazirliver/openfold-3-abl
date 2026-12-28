"""Portable replay receipts, no checkpoint reader or GPU required."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import summarize
from scripts.openbind.profiling import rank_clock_report as probe
from scripts.openbind.profiling.test_rank_clock import example


def write(path, row):
    path.write_text(json.dumps(row))


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixture(root, job=9901):
    runs = []
    for side in ("control", "clocked"):
        run = root / side / "runs" / f"replay-cueq-384-{job}"
        runs.append(run)
        (run / "metrics").mkdir(parents=True)
        (run / "checkpoints").mkdir()
        target = run / "checkpoints/private.ckpt"
        target.write_bytes(b"unreadable as a checkpoint")
        target.with_name("last.ckpt").symlink_to(target.name)
        (run / "runner.yaml").write_text(side)
        (run / "inputs.sha256").write_text(
            f"{hashlib.sha256(side.encode()).hexdigest()}  runner.yaml\n"
            f"{'a' * 64}  /private/node-cueq-384-8034/checkpoints/last.ckpt\n"
            f"{'b' * 64}  tiny.sha256\n{'c' * 64}  metrics.py\n"
        )
        (run / "runtime-8399.sha256").write_text("d" * 64)
        write(
            run / "dispatch.json",
            dict(_cueq_triangle_attn=376, _cueq_triangle_mult=328),
        )
        changed = dict(max_abs=0.01, trunk_max_abs=0.009, changed=8)
        write(
            run / "verified.json",
            dict(
                global_step=10,
                next_epoch=2,
                lr=0.01,
                model_entries=10,
                ema_entries=10,
                adam_slots=9,
                online_delta=changed,
                ema_delta=changed,
                sha256="e" * 64,
            ),
        )
        for rank in range(8):
            rows = [
                dict(
                    event="start",
                    rank=rank,
                    world_size=8,
                    epoch=1,
                    step=5,
                    requested_backends=dict(
                        use_cueq_triangle_kernels=True,
                        use_triton_triangle_kernels=False,
                        use_deepspeed_evo_attention=False,
                    ),
                    precision="bf16-mixed",
                    matmul_precision="high",
                    diffusion_samples=32,
                    device_assignment=f"{rank:064x}",
                    torch_version="2.10.0+cu128",
                    device="NVIDIA H100 80GB HBM3",
                )
            ]
            for step in range(6, 11):
                draw = dict(
                    pdb_id=["private"],
                    preferred_chain_or_interface=["A"],
                    crop_sha256=f"{rank + 100 * step:064x}",
                    tokens=384,
                    valid_tokens=320,
                    recycles=1,
                    grad_norm=2.0,
                    components={"loss": 1.0},
                )
                rows.append(
                    dict(
                        event="update",
                        rank=rank,
                        epoch=1,
                        step=step,
                        local_step=step - 5,
                        microbatches=[draw],
                        loss=1.0,
                        grad_norm=2.0,
                        lr=(step - 1) / 1000,
                        finite=True,
                        seconds=1.0 if side == "clocked" else 2.0,
                    )
                )
            rows.extend(
                (
                    dict(
                        event="epoch_end",
                        rank=rank,
                        epoch=1,
                        step=10,
                        timed_updates=0,
                        timed_seconds=0.0,
                    ),
                    dict(event="end", rank=rank, step=10),
                )
            )
            lines(run / f"metrics/rank-{rank:05d}.jsonl", rows)
        write(run / "summary.json", summarize.load_run(run)[0])
    for rank in range(8):
        folder = root / f"clock/rank-{rank}"
        folder.mkdir(parents=True)
        receipt = example(rank, stop=10)
        receipt["phases_ns"]["epoch"] = 5100000000 + rank
        receipt["elapsed_ns"] = sum(receipt["phases_ns"].values())
        write(folder / "rank-clock.json", receipt)
    groups = {
        k: dict(
            bitwise_equal=True,
            changed=0,
            tensors=n,
            max_abs=0.0,
            max_abs_key=None,
            rms=0.0,
            relative_l2=0.0,
        )
        for k, n in (("online", 10), ("ema", 10), ("exp_avg", 9), ("exp_avg_sq", 9))
    }
    write(
        root / "endpoint.json",
        dict(
            global_step=10,
            next_epoch=2,
            lr=0.01,
            world_size=8,
            rng_equal=True,
            rng_digest_equal=True,
            rng_changed_ranks={},
            status="bitwise_equal",
            **groups,
        ),
    )
    return runs


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.control, self.clocked = fixture(self.root)
        self.endpoint = self.root / "endpoint.json"

    def cli(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-m", probe.__name__, "9901"],
            env=dict(PYTHONPATH=str(Path(__file__).resolve().parents[3])),
            cwd=self.root,
            text=True,
            capture_output=True,
        )

    def test_stdlib_export_no_checkpoint_reads_or_speedup(self):
        opened = Path.open

        def safe(p, *args, **kwargs):
            self.assertNotEqual(p.suffix, ".ckpt")
            return opened(p, *args, **kwargs)

        with patch.object(Path, "open", safe):
            report = probe.report(self.root, 9901)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), report)
        self.assertEqual(report["clocked"]["all_updates_seconds"], 5.0)
        self.assertEqual(report["control"]["all_updates_seconds"], 10.0)
        self.assertEqual(
            report["clock"]["elapsed_ns"]["max"],
            max(r["elapsed_ns"] for r in report["clock"]["ranks"]),
        )
        self.assertTrue(report["endpoint"]["all_tensors_bitwise_equal"])
        self.assertEqual((report["matched_draws"], report["timed_updates"]), (40, 0))
        for secret in (
            "private",
            "max_abs_key",
            "speedup",
            "ratio",
            "a" * 64,
            str(self.root),
        ):
            self.assertNotIn(secret, result.stdout)

    def test_details_selection_and_checkpoint_size(self):
        from scripts.openbind.profiling.test_rank_clock_init import example as init
        from scripts.openbind.profiling.test_rank_clock_save import example as save

        for rank in range(8):
            write(self.root / f"clock/rank-{rank}/initializer.json", init(rank))
        folder = self.root / "clock/rank-0"
        size = (self.clocked / "checkpoints/last.ckpt").stat().st_size
        row = save(json.loads((folder / "rank-clock.json").read_text()), size)
        write(folder / "serialization.json", row)
        self.assertNotEqual(self.cli().returncode, 0)
        (self.root / "selection").write_text("details\n")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        clocks = json.loads(result.stdout)["clock"]
        self.assertEqual(clocks["initialization"], [init(rank) for rank in range(8)])
        self.assertEqual(clocks["serialization"], row)
        write(folder / "serialization.json", dict(row, bytes=size + 1))
        self.assertNotEqual(self.cli().returncode, 0)

    def test_numerical_drift_and_serialization_only_are_distinguished(self):
        data = probe.read(self.endpoint)
        data.update(status="representation_drift", rng_digest_equal=False)
        write(self.endpoint, data)
        result = probe.report(self.root, 9901)["endpoint"]
        self.assertTrue(result["rng_equal"] and result["all_tensors_bitwise_equal"])
        self.assertFalse(result["rng_digest_equal"])
        data["status"] = "numerical_drift"
        data["online"].update(
            changed=1,
            bitwise_equal=False,
            max_abs_key="private",
            max_abs=0.005,
            rms=0.001,
            relative_l2=0.002,
        )
        write(self.endpoint, data)
        result = probe.report(self.root, 9901)["endpoint"]
        self.assertFalse(result["all_tensors_bitwise_equal"])
        self.assertEqual(result["online"]["max_abs"], 0.005)
        self.assertNotIn("private", json.dumps(result))

    def entry_pair(self, selection):
        from scripts.openbind.profiling import rank_clock_compare_entry as entry

        self.clocked.parents[1].rename(self.root / "repeat")
        shutil.rmtree(self.root / "clock")
        (self.root / "selection").write_text(selection + "\n")
        for role in entry.ROLES:
            folder = self.root / "entry" / role
            folder.mkdir(parents=True)
            for rank in range(8):
                fp = dict(sha256=f"{rank + 1:064x}", tensors=2, nbytes=16)
                write(
                    folder / f"rank-{rank}.json",
                    dict(
                        rank=rank,
                        state=dict.fromkeys(entry.STATE, fp),
                        draws=[
                            dict(step=i, **dict.fromkeys(entry.DRAW, fp))
                            for i in entry.STEPS
                        ],
                    ),
                )

    def publication_files(self):
        from scripts.openbind.profiling.test_rank_clock_publish import example

        for role in ("control", "repeat"):
            folder = self.root / "publish" / role
            folder.mkdir(parents=True)
            run = self.root / role / "runs" / self.control.name
            last = run / "checkpoints/last.ckpt"
            target = last.resolve().rename(last.with_name("1-10.ckpt"))
            last.unlink()
            last.symlink_to(target.name)
            for i in range(8):
                write(
                    folder / f"rank-{i}.json",
                    example(i, role == "repeat", size=target.stat().st_size),
                )

    def test_publication(self):
        from scripts.openbind.profiling.test_rank_clock_publish import example

        self.clocked.parents[1].rename(self.root / "repeat")
        shutil.rmtree(self.root / "clock")
        (self.root / "selection").write_text("publish\n")
        self.publication_files()
        report = probe.report(self.root, 9901)
        self.assertTrue(report["observed"])
        self.assertIsNone(report["clock"])
        self.assertEqual(len(report["publish"]["control"]), 8)
        self.assertEqual(json.loads(self.cli().stdout), report)
        path = self.root / "publish/repeat/rank-0.json"
        before = path.read_bytes()
        for invalid in (example(0, True), example(0, False), example(3, True)):
            write(path, invalid)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        path.write_bytes(before)
        (self.root / "selection").write_text("repeat\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def restart_pair(self):
        from scripts.openbind.profiling.test_rank_clock_resume import example as resume

        self.entry_pair("restart")
        self.publication_files()
        for role in ("control", "repeat"):
            folder = self.root / "resume" / role
            folder.mkdir(parents=True)
            for rank in range(8):
                write(folder / f"rank-{rank}.json", resume(rank, role == "repeat"))
        path = self.root / "boundaries"
        marks = ("begin", "srun", "trained", "verified", "end")
        path.write_text(
            "".join(
                f"{1900000000 + offset}.{i:09d} {role} {mark}\n"
                for role, times in (
                    ("control", (0, 3, 31, 35, 37)),
                    ("repeat", (38, 41, 60, 64, 90)),
                )
                for i, (mark, offset) in enumerate(zip(marks, times, strict=True))
            )
        )
        return path

    def test_restart_common_intervals_and_private_reports(self):
        self.restart_pair()
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["entry"]["all_equal"])
        self.assertTrue(report["endpoint"]["all_tensors_bitwise_equal"])
        self.assertEqual(report["matched_draws"], 40)
        self.assertEqual(report["timed_updates"], 0)
        self.assertEqual(report["resume"]["matched_constructor_rng"], 8)
        self.assertIn("local", report["publish"]["repeat"][0])
        self.assertIn("control", report["publish"]["control"][0])
        for role, seconds, tail in (("control", 28, 2), ("repeat", 19, 26)):
            self.assertEqual(
                report["restart"][role],
                dict(
                    setup_ns=3_000_000_001,
                    srun_ns=seconds * 10**9 + 1,
                    verify_ns=4_000_000_001,
                    through_verified_ns=(seconds + 7) * 10**9 + 3,
                    after_verified_ns=tail * 10**9 + 1,
                ),
            )
        for secret in (
            "speedup",
            "private",
            "sha256",
            str(self.root),
            "1900000000.000000000",
        ):
            self.assertNotIn(secret, result.stdout)

    def test_restart_requires_both_probes_and_valid_intervals(self):
        path = self.restart_pair()
        text = path.read_text()
        for bad in (
            text + text,
            text.replace("repeat srun", "control srun"),
            text.replace("1900000031", "1900000003"),
            text.replace("1900000060", "1900000070"),
            text.replace("000000003 control verified", "bad control verified"),
        ):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        path.write_text(text)
        for area in ("entry", "resume", "publish"):
            file = self.root / area / "repeat/rank-7.json"
            original = file.read_bytes()
            file.unlink()
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
            file.write_bytes(original)
        for mode in ("resume", "publish", "entry", "repeat"):
            (self.root / "selection").write_text(mode + "\n")
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)

    def restart_recheck(self):
        marks = self.restart_pair()
        (self.root / "selection").write_text("restart-recheck\n")
        for folder in ("", "entry", "resume", "publish"):
            parent = self.root / folder
            shutil.copytree(parent / "control", parent / "recheck", symlinks=True)
        with marks.open("a") as stream:
            for key, offset in zip(
                ("begin", "srun", "trained", "verified", "end"),
                (91, 96, 123, 127, 190),
                strict=True,
            ):
                stream.write(f"{1900000000 + offset}.000000000 recheck {key}\n")
        receipt = probe.read(self.endpoint)
        for left, right, name in (
            ("repeat", "control", "endpoint.json"),
            ("repeat", "recheck", "repeat_vs_recheck.json"),
            ("recheck", "control", "recheck_vs_control.json"),
        ):
            write(self.root / name, [left, right, receipt])
        return self.root / "recheck/runs" / self.control.name

    def test_restart_recheck_export(self):
        final = self.restart_recheck()
        p = self.root / "resume/recheck/rank-7.json"
        write(p, dict(probe.read(p), constructor_ns=109))
        path = final / "metrics/rank-00000.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[1].update(loss=2.0, grad_norm=9.0)
        sample = rows[1]["microbatches"][0]
        sample["components"]["loss"], sample["grad_norm"] = 2.0, 9.0
        lines(path, rows)
        write(final / "summary.json", summarize.load_run(final)[0])
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(row["matched_draws"], 40)
        self.assertEqual(row["timed_updates"], 0)
        self.assertEqual(row["draws"][0]["loss"], [1, 1, 2])
        self.assertEqual(row["draws"][0]["preclip"], [2, 2, 9])
        self.assertEqual(row["max_abs_grad_norm_delta"], 0)
        self.assertTrue(row["entry"]["all_equal"] and row["entry"]["recheck_equal"])
        self.assertEqual(row["resume"]["recheck_ns"], [100] * 7 + [109])
        self.assertEqual(row["recheck"]["all_updates_seconds"], 10)
        self.assertIn("control", row["publish"]["recheck"][0])
        self.assertEqual(row["restart"]["recheck"]["through_verified_ns"], 36 * 10**9)
        self.assertEqual(row["restart"]["recheck"]["after_verified_ns"], 63 * 10**9)
        for pair in ("repeat_vs_recheck", "recheck_vs_control"):
            self.assertEqual(row[pair]["max_abs_grad_norm_delta"], 7)
            self.assertEqual(row[pair]["endpoint"], row["endpoint"])
        for secret in ("sha256", "private", "1900000091", "speedup", str(self.root)):
            self.assertNotIn(secret, result.stdout)

    def test_restart_recheck_requires_all_three_comparisons(self):
        final = self.restart_recheck()
        for name in (
            "endpoint.json",
            "repeat_vs_recheck.json",
            "recheck_vs_control.json",
        ):
            path = self.root / name
            a, b, row = probe.read(path)
            for bad in ([b, a, row], [a, b, dict(row, rng_equal=False)], row):
                write(path, bad)
                with self.subTest(path=name), self.assertRaises(ValueError):
                    probe.report(self.root, 9901)
            write(path, [a, b, row])
        path = self.root / "boundaries"
        before = path.read_bytes()
        path.write_bytes(before.replace(b"recheck trained", b"repeat trained"))
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        path.write_bytes(before)
        for area, change in (
            ("entry", lambda row: row["state"]["ema"].update(sha256="e" * 64)),
            ("entry", lambda row: row["draws"][-1]["rng"].update(sha256="e" * 64)),
            ("resume", lambda row: row.update(trial=True)),
            ("resume", lambda row: row.update(after="e" * 64)),
            ("publish", lambda row: row.update(trial=True)),
        ):
            path = self.root / area / "recheck/rank-7.json"
            original = path.read_bytes()
            row = probe.read(path)
            change(row)
            write(path, row)
            with self.subTest(area=area), self.assertRaises(ValueError):
                probe.report(self.root, 9901)
            path.unlink()
            path.hardlink_to(self.root / area / "control/rank-7.json")
            with self.subTest(shared=area), self.assertRaises(ValueError):
                probe.report(self.root, 9901)
            path.unlink()
            path.write_bytes(original)
        for name, changes in (
            ("dispatch.json", dict(_cueq_triangle_mult=99)),
            ("verified.json", dict(global_step=11)),
            ("summary.json", dict(updates=6)),
        ):
            path = final / name
            original = path.read_bytes()
            write(path, probe.read(path) | changes)
            with self.subTest(file=name), self.assertRaises(ValueError):
                probe.report(self.root, 9901)
            path.write_bytes(original)
        (self.root / "selection").write_text("restart\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        (self.root / "selection").write_text("restart-recheck\n")
        self.assertTrue(probe.report(self.root, 9901)["entry"]["recheck_equal"])
        target = final / "checkpoints/1-10.ckpt"
        target.unlink()
        target.hardlink_to(self.control / "checkpoints/1-10.ckpt")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def test_entry_compares_digests_on_stage(self):
        self.entry_pair("entry")
        report = probe.report(self.root, 9901)
        self.assertTrue(report["observed"])
        self.assertIsNone(report["clock"])
        self.assertTrue(report["entry"]["all_equal"])
        self.assertEqual(report["entry"]["draws"]["device"]["compared"], 40)
        receipt = self.root / "entry/repeat/rank-3.json"
        row = probe.read(receipt)
        self.assertNotIn(row["state"]["ema"]["sha256"], json.dumps(report))
        row["draws"][1]["cpu"]["sha256"] = "a" * 64
        row["state"]["ema"]["nbytes"] += 1
        write(receipt, row)
        report = probe.report(self.root, 9901)["entry"]
        self.assertFalse(report["all_equal"])
        self.assertEqual(report["state"]["ema"]["mismatches"], [3])
        self.assertEqual(report["draws"]["cpu"]["mismatches"], [dict(rank=3, step=7)])
        for bad in [
            dict(row, rank=True),
            dict(row, draws=row["draws"][1:]),
            dict(row, path="hidden"),
        ]:
            write(receipt, bad)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        write(receipt, row)
        receipt.with_name("rank-8.json").symlink_to(receipt)
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def test_resume_requires_matched_strict_restores_and_entry(self):
        from scripts.openbind.profiling.test_rank_clock_resume import example as resume

        self.entry_pair("resume")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        expected = {}
        for role, trial in (("control", False), ("repeat", True)):
            folder = self.root / "resume" / role
            folder.mkdir(parents=True)
            rows = [resume(rank, trial) for rank in range(8)]
            for rank, row in enumerate(rows):
                write(folder / f"rank-{rank}.json", row)
            expected["candidate_ns" if trial else "control_ns"] = [
                row["constructor_ns"] for row in rows
            ]
        expected["matched_constructor_rng"] = 8
        expected["per_rank"] = rows[0]["restore"]
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["resume"], expected)
        self.assertTrue(report["observed"] and report["entry"]["all_equal"])
        self.assertEqual(report["entry"]["draws"]["rng"]["compared"], 40)
        self.assertEqual((report["matched_draws"], report["timed_updates"]), (40, 0))
        self.assertIsNone(report["clock"])
        self.assertIn("repeat", report)
        for secret in (
            "speedup",
            "private",
            str(self.root),
            rows[0]["after"],
            rows[0]["order"],
        ):
            self.assertNotIn(secret, result.stdout)

        proof = self.root / "resume/repeat/rank-4.json"
        original = probe.read(proof)
        for bad in (
            dict(original, after="f" * 64),
            dict(original, restore=dict(original["restore"], verified=1)),
        ):
            write(proof, bad)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        write(proof, original)
        selector = self.root / "selection"
        selector.write_text("entry\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        selector.write_text("resume\n")
        receipt = self.root / "entry/repeat/rank-6.json"
        row = probe.read(receipt)
        row["draws"][-1]["device"]["sha256"] = "a" * 64
        write(receipt, row)
        failed = self.cli()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertEqual(failed.stderr.strip(), "Invalid replay benchmark evidence")

    def boundary_pair(self):
        from scripts.openbind.profiling.test_rank_clock_boundary import example

        self.entry_pair("boundary")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        for role in ("control", "repeat"):
            folder = self.root / "boundary" / role
            folder.mkdir(parents=True)
            for rank in range(8):
                write(
                    folder / f"rank-{rank}.json",
                    dict(rank=rank, step=6, fingerprints=example(atoms=7 + rank)),
                )

    def test_first_forward_mismatch_ranks_only(self):
        from scripts.openbind.profiling.rank_clock_boundary import KEYS

        self.boundary_pair()
        report = probe.report(self.root, 9901)
        self.assertTrue(report["entry"]["all_equal"])
        self.assertTrue(report["boundary"]["all_equal"])
        self.assertTrue(report["observed"])
        self.assertIsNone(report["clock"])
        self.assertNotIn("resume", report)
        for rank in (7, 2):
            path = self.root / f"boundary/repeat/rank-{rank}.json"
            row = probe.read(path)
            row["fingerprints"]["encoder"]["sha256"] = "d" * 64
            if rank == 2:
                row["fingerprints"]["loss"]["sha256"] = "f" * 64
            write(path, row)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)["boundary"]
        self.assertEqual(summary.keys(), {"step", "all_equal", "values"})
        self.assertFalse(summary["all_equal"])
        self.assertEqual(summary["step"], 6)
        self.assertEqual(set(summary["values"]), set(KEYS))
        expected = dict(encoder=[2, 7], loss=[2])
        for key, group in summary["values"].items():
            self.assertEqual(
                group.keys(), {"compared", "mismatches", "tensors", "nbytes"}
            )
            self.assertEqual(group["compared"], 8)
            self.assertEqual(group["mismatches"], expected.get(key, []))
            self.assertEqual(group["tensors"], [8, 8])
        total = sum(range(7, 15)) * 128 * 4
        self.assertEqual(summary["values"]["linear_q_input"]["nbytes"], [total, total])
        for secret in ("sha256", "d" * 64, "f" * 64, "private", str(self.root)):
            self.assertNotIn(secret, result.stdout)

    def test_boundary_rejects_wrong_mode_entry_drift_or_tampering(self):
        self.boundary_pair()
        selector = self.root / "selection"
        selector.write_text("entry\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        selector.write_text("boundary\n")
        path = self.root / "boundary/repeat/rank-0.json"
        control = self.root / "boundary/control/rank-0.json"
        row = probe.read(path)
        for bad in (
            dict(row, rank=False),
            dict(row, rank=1),
            dict(row, step=7),
            dict(row, path="hidden"),
            dict(row, fingerprints={}),
        ):
            write(path, bad)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        path.unlink()
        path.symlink_to(control)
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        path.unlink()
        path.hardlink_to(control)
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        path.unlink()
        write(path, row)
        stale = path.with_name("rank-8.json")
        write(stale, row)
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        stale.unlink()
        self.assertTrue(probe.report(self.root, 9901)["boundary"]["all_equal"])
        inputs = self.root / "entry/repeat/rank-3.json"
        row = probe.read(inputs)
        row["draws"][-1]["rng"]["sha256"] = "a" * 64
        write(inputs, row)
        failed = self.cli()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertEqual(failed.stderr.strip(), "Invalid replay benchmark evidence")

    def reduce_pair(self, *, stable=False):
        if stable:
            from scripts.openbind.profiling.test_rank_clock_stable import (
                example as counts,
            )
        else:
            from scripts.openbind.profiling.test_rank_clock_reduce import (
                example as counts,
            )

        mode = "stable" if stable else "reduce"
        self.boundary_pair()
        (self.root / "selection").write_text(mode + "\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        for role in ("control", "repeat"):
            folder = self.root / mode / role
            folder.mkdir(parents=True)
            for rank in range(8):
                proof = counts(atoms=7 + rank)
                if role == "repeat" and not stable:
                    proof["fast"].update(
                        sum=rank + 1,
                        sum_runs=1,
                        mean=rank + 1,
                        mean_runs=1,
                        live=rank + 1,
                        live_runs=1,
                    )
                    proof["between"].update(sum=2, mean=1)
                write(folder / f"rank-{rank}.json", dict(rank=rank, proof=proof))

    def test_reduction_summary_has_only_counts(self):
        self.reduce_pair()
        path = self.root / "boundary/repeat/rank-5.json"
        boundary = probe.read(path)
        boundary["fingerprints"]["encoder"]["sha256"] = "d" * 64
        write(path, boundary)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["entry"]["all_equal"])
        self.assertEqual(report["boundary"]["values"]["encoder"]["mismatches"], [5])
        self.assertTrue(report["observed"])
        self.assertIsNone(report["clock"])
        summary = report["reduce"]
        self.assertEqual(
            summary.keys(), {"step", "paired_ranks", "repeats", "control", "repeat"}
        )
        self.assertEqual(
            (summary["step"], summary["paired_ranks"], summary["repeats"]), (6, 8, 8)
        )
        for role in ("control", "repeat"):
            totals = summary[role]
            self.assertEqual(totals["calls"], 8)
            self.assertEqual(totals["scatter_calls"], 256)
            self.assertEqual(totals["atoms"], sum(range(7, 15)))
            self.assertFalse(any(totals["deterministic"].values()))
        self.assertFalse(any(summary["control"]["fast"].values()))
        self.assertEqual(summary["repeat"]["fast"]["mean"], 36)
        self.assertEqual(summary["repeat"]["fast"]["live_runs"], 8)
        self.assertEqual(summary["repeat"]["between"], dict(sum=16, mean=8, count=0))
        for secret in ("sha256", "d" * 64, "private", "speedup", str(self.root)):
            self.assertNotIn(secret, result.stdout)

    def test_stable_reports_live_counts_and_preserves_boundary_mismatches(self):
        self.reduce_pair(stable=True)
        path = self.root / "boundary/repeat/rank-5.json"
        boundary = probe.read(path)
        boundary["fingerprints"]["encoder"]["sha256"] = "d" * 64
        write(path, boundary)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["entry"]["all_equal"])
        self.assertEqual(report["boundary"]["values"]["encoder"]["mismatches"], [5])
        self.assertTrue(report["observed"])
        self.assertIsNone(report["clock"])
        self.assertEqual(report["timed_updates"], 0)
        self.assertNotIn("reduce", report)
        totals = dict(calls=8, atoms=sum(range(7, 15)), scatter_calls=16)
        self.assertEqual(
            report["stable"],
            dict(step=6, paired_ranks=8, control=totals, repeat=totals),
        )
        for secret in ("sha256", "d" * 64, "private", "speedup", str(self.root)):
            self.assertNotIn(secret, result.stdout)

    def test_stable_rejects_mismatched_or_missing_receipts(self):
        self.invalid_reduction(stable=True)

    def test_reduce_rejects_mismatched_or_missing_receipts(self):
        self.invalid_reduction(stable=False)

    def invalid_reduction(self, *, stable):
        from scripts.openbind.profiling.test_rank_clock_boundary import example as fp

        mode = "stable" if stable else "reduce"
        self.reduce_pair(stable=stable)
        selector = self.root / "selection"
        selector.write_text("boundary\n")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        selector.write_text(mode + "\n")
        other = self.root / ("reduce" if stable else "stable")
        other.mkdir()
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        other.rmdir()
        path = self.root / mode / "control/rank-0.json"
        row = probe.read(path)
        for bad in (
            dict(row, rank=False),
            dict(row, rank=1),
            dict(row, private=1),
            dict(row, proof=dict(row["proof"], step=7)),
            dict(row, proof=dict(row["proof"], atoms=8)),
            dict(row, proof=dict(row["proof"], scatter_calls=30)),
        ):
            write(path, bad)
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        path.unlink()
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        write(path, row)
        # Same counts in both arms cannot mask a wrong per-rank shape.
        for role in ("control", "repeat"):
            boundary = self.root / f"boundary/{role}/rank-0.json"
            write(boundary, dict(rank=0, step=6, fingerprints=fp(8)))
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        for role in ("control", "repeat"):
            boundary = self.root / f"boundary/{role}/rank-0.json"
            write(boundary, dict(rank=0, step=6, fingerprints=fp(7)))
        self.assertEqual(probe.report(self.root, 9901)[mode]["paired_ranks"], 8)
        path = self.root / "entry/repeat/rank-7.json"
        entry = probe.read(path)
        entry["draws"][0]["device"]["sha256"] = "f" * 64
        write(path, entry)
        failed = self.cli()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertEqual(failed.stderr.strip(), "Invalid replay benchmark evidence")

    def test_repeat_controls(self):
        new = self.root / "repeat"
        (self.root / "selection").write_text("repeat")
        self.clocked.parents[1].rename(new)
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        shutil.rmtree(self.root / "clock")
        row = probe.report(self.root, 9901)
        self.assertIsNone(row["clock"])
        self.assertFalse(row["observed"])
        self.assertNotIn("clocked", row)
        self.assertEqual(row["repeat"]["mean_loss"], row["control"]["mean_loss"])
        self.assertEqual(len(row["draws"]), 40)
        self.assertEqual(
            row["draws"][-1], dict(step=10, rank=7, loss=[1.0, 1.0], preclip=[2.0, 2.0])
        )
        write(self.control / "dispatch.json", {})
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def test_rng_and_endpoint_rejections(self):
        original = probe.read(self.endpoint)
        for updates in (
            dict(rng_equal=False),
            dict(rng_changed_ranks={"cpu": [1]}),
            dict(next_epoch=3),
            dict(global_step=11),
            dict(world_size=16),
            dict(lr=0.009),
            dict(status="numerical_drift"),
            dict(online=dict(original["online"], tensors=1)),
            dict(exp_avg=dict(original["exp_avg"], changed=1)),
            dict(ema=dict(original["ema"], relative_l2=float("nan"))),
        ):
            write(self.endpoint, dict(original, **updates))
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)

    def test_recomputed_metrics_reject_mismatch(self):
        path = self.clocked / "metrics/rank-00000.jsonl"
        original = path.read_text()
        for mutate in (
            lambda events: events[1]["microbatches"][0].update(recycles=2),
            lambda events: events[1]["microbatches"][0].update(valid_tokens=1),
            lambda events: events[1].update(finite=False),
            lambda events: events[0].update(device_assignment="f" * 64),
            lambda events: events[1].update(seconds=50.0),
        ):
            rows = [json.loads(s) for s in original.splitlines()]
            mutate(rows)
            lines(path, rows)
            write(self.clocked / "summary.json", summarize.load_run(self.clocked)[0])
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
        for p in (self.clocked / "metrics").glob("*.jsonl"):
            rows = [json.loads(s) for s in p.read_text().splitlines()]
            rows[1].update(seconds=1.0, lr=0.003)
            lines(p, rows)
        write(self.clocked / "summary.json", summarize.load_run(self.clocked)[0])
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def test_reject_stale_proofs_and_broken_links(self):
        for name, bad in (
            ("summary.json", dict(updates=3)),
            ("verified.json", dict(next_epoch=1)),
            ("verified.json", dict(lr=0.02)),
            ("verified.json", dict(adam_slots=3)),
        ):
            path = self.control / name
            original = probe.read(path)
            write(path, dict(original, **bad))
            with self.assertRaises(ValueError):
                probe.report(self.root, 9901)
            write(path, original)
        target = self.clocked / "checkpoints/last.ckpt"
        target.unlink()
        target.symlink_to(self.control / "checkpoints/last.ckpt")
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)

    def test_provenance_and_sanitized_cli_errors(self):
        path = self.control / "runtime-8399.sha256"
        path.write_text("f" * 64)
        write(self.control / "summary.json", summarize.load_run(self.control)[0])
        with self.assertRaises(ValueError):
            probe.report(self.root, 9901)
        self.endpoint.unlink()
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "Invalid replay benchmark evidence")


if __name__ == "__main__":
    unittest.main()
