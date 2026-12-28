"""Dry launch, staged receipt checks and synthetic kernel smoke callbacks."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts import openbind
from scripts.openbind.profiling import rerun, residual_trial, suite, tpf_slot_observer
from scripts.openbind.profiling import test_bmm_probe as bmm
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_residual_trial import example
from scripts.openbind.profiling.test_stack_prefix import (
    chunk_rows,
    grad_rows,
    layout,
    metrics,
)

RECYCLES = (1, 3, 1, 2, 1)


def checks(rank):
    return [
        dict(step=step, rank=rank, proof=example(n))
        for step, n in enumerate(RECYCLES, 201)
    ]


class _KernelProbe:
    label = "residual"
    settings = {"residual_check": True}
    trial = residual_trial
    receipts = staticmethod(checks)
    command = [*bmm.BmmProbeTest.command, "--residual-check"]
    check = bmm.BmmProbeTest.check

    @classmethod
    def setUpClass(cls):
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            shared_prefetch=8,
            experiment="stack-compile",
            **cls.settings,
        )
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-smoke").read_text().strip()
        )
        run = cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        reference = cls.reference = root / "runs/compare-cueq-768-8058"
        audit = cls.audit = root / "audit-8050"
        for path in (run / "metrics", reference / "metrics", audit):
            path.mkdir(parents=True)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
                for r in range(8)
            )
        )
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
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            metrics(rank, audit, reference, run, True)
            # Exercise varying recycle counts in both compiled and reference logs.
            name = f"rank-{rank:05d}.jsonl"
            for file in (
                run / "metrics" / (name + ".partial"),
                reference / "metrics" / name,
            ):
                events = list(map(json.loads, file.read_text().splitlines()))
                for index, n in enumerate(RECYCLES, 1):
                    events[index]["microbatches"][0]["recycles"] = n
                file.write_text("".join(json.dumps(r) + "\n" for r in events))
            write(out / f"{cls.label}-checks.json", cls.receipts(rank))
            write(
                out / "update-checks.json",
                [dict(r, rank=rank, crop=768) for r in grad_rows()],
            )
            write(
                run / f"chunk-{rank:05d}.json",
                [dict(r, rank=rank) for r in chunk_rows(True)],
            )
        write(attempt / "rank-0/pair-layout.json", layout())
        cls.proof = attempt / f"rank-7/{cls.label}-checks.json"
        cls.env = dict(
            PYTHONPATH=str(root / "candidate/src"),
            PAIR_ROOT=str(root),
            STAGE=str(root),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            STOP="205",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            PARENT="parent-cueq-384-8051",
            SLURM_JOB_NUM_NODES="1",
            SLURM_NTASKS="8",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="8",
        )

    def test_callback_scope_and_abort(self):
        class Metrics:
            on_train_start = on_train_batch_start = Mock()
            on_train_batch_end = on_exception = _flush_ready = Mock()

        modules = {
            name: Mock()
            for name in (
                "torch",
                "torch.utils.data.dataloader",
                "openfold3.core.model.layers",
                "openfold3.core.model.primitives",
                "openfold3.core.utils",
            )
        }
        modules["torch"].cuda.memory_allocated.return_value = 0
        modules["torch"].cuda.memory_reserved.return_value = 0
        for rank, abort in ((0, False), (7, False), (7, True)):
            out = Path(self.enterContext(tempfile.TemporaryDirectory()))
            env = dict(self.env, SLURM_PROCID=str(rank), OUT=str(out))
            receipts = self.receipts(rank)
            trackers = [Mock() for _ in receipts]
            for tracker, row in zip(trackers, receipts, strict=True):
                tracker.close.return_value = row["proof"]
            with (
                self.subTest(rank=rank, abort=abort),
                patch.dict(os.environ, env, clear=True),
                patch.dict(sys.modules, modules),
                patch.object(sys, "argv", ["trace_rank.py", "synthetic"]),
                patch.object(
                    openbind,
                    "metrics",
                    SimpleNamespace(UpdateMetrics=Metrics),
                    create=True,
                ),
                patch.object(openbind, "pilot_rank", Mock(), create=True),
                patch.object(self.trial, "install", side_effect=trackers) as install,
                patch.object(
                    self.trial, "validate", wraps=self.trial.validate
                ) as validate,
            ):
                trace = runpy.run_path(
                    str(self.attempt / "tools/trace_rank.py"), run_name="__main__"
                )
                callback = trace["Trace"]()
                trainer = Mock(
                    global_rank=rank, global_step=200, world_size=8, optimizers=[Mock()]
                )
                module = Mock()
                module.model.named_modules.return_value = []
                file = out / f"{self.label}-checks.json"
                with patch.dict(
                    callback.on_train_start.__globals__,
                    instrument=Mock(),
                    pair_smoke=Mock(),
                ):
                    callback.on_train_start(trainer, module)
                for index, tracker in enumerate(trackers):
                    callback.on_train_batch_start(trainer, module, None, index)
                    self.assertEqual(
                        install.call_args_list,
                        [
                            call(module.model, crop=768, rank=rank, step=201 + i)
                            if self.label in ("adds", "head", "overlap")
                            else call(module.model, crop=768)
                            for i in range(index + 1)
                        ],
                    )
                    if abort and index == 2:
                        callback.on_exception(trainer, module, ValueError())
                        tracker.remove.assert_called_once_with()
                        tracker.close.assert_not_called()
                        self.assertFalse(file.exists())
                        break
                    trainer.global_step += 1
                    callback.on_train_batch_end(trainer, module, None, None, index)
                    tracker.close.assert_called_once_with()
                    validate.assert_called_with(receipts[index]["proof"], crop=768)
                if not abort:
                    with self.assertRaises(trace["PrefixComplete"]):
                        callback.on_train_batch_start(trainer, module, None, 5)
                    self.assertEqual(json.loads(file.read_bytes()), receipts)
                    self.assertEqual(install.call_count, 5)


class ResidualProbeTest(_KernelProbe, unittest.TestCase):
    def test_single_smoke(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_residual_probe(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.STACK_CONTROL_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["residual_trial_sha256"], rerun.RESIDUAL_TRIAL)
        self.assertEqual(plan["residual_bf16_sha256"], rerun.RESIDUAL_BF16)
        self.assertNotIn("bmm_observer_sha256", plan)
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
        self.assertIn("-t 00:15:00", cmd)
        self.assertEqual(
            (self.attempt / "config").read_text().strip(),
            "turbo 768 markers 202 204 205 0",
        )
        self.check()

    def test_isolated_scope(self):
        for flags in (
            [],
            ["--candidate-phases"],
            ["--candidate-smoke", "--bmm-pack-check"],
            ["--candidate-smoke", "--bmm-probe"],
            ["--candidate-smoke", "--stack-loop"],
            ["--candidate-smoke", "--stack-16"],
            ["--candidate-smoke", "--crop", "640"],
            ["--candidate-smoke", "--experiment", "loss-compile"],
            ["--candidate-smoke", "--node", "a,b", "--per-node", "4"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        for delta in (
            dict(bmm_observer_sha256=rerun.BMM_OBSERVER),
            dict(stack_loop=True),
            dict(stop=244),
            dict(nodes=2, per_node=4),
            dict(rank=1),
            dict(observe=1),
            dict(manifests=self.plan["manifests"] | {"baseline/core": "0" * 64}),
            dict(jobs=[["candidate", "candidate-smoke", "off"]]),
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                rerun.validate_residual_probe(self.plan | delta)
        with self.assertRaises(ValueError):
            rerun.validate_bmm_probe(self.plan)

    def test_helper_pins_and_original_evidence(self):
        for helper in ("residual_trial", "residual_bf16"):
            key = helper + "_sha256"
            for side in ("baseline", "candidate"):
                file = (
                    self.root
                    / side
                    / "src/scripts/openbind/profiling"
                    / (helper + ".py")
                )
                self.assertEqual(rerun.sha(file), self.plan[key])
            with self.assertRaises(ValueError):
                rerun.validate_residual_probe(self.plan | {key: "0" * 64})
            with self.assertRaises(ValueError):
                rerun.validate_residual_probe(
                    {k: v for k, v in self.plan.items() if k != key}
                )
            with replaced(file, file.read_text(), file.read_text() + "\n# changed\n"):
                self.check(valid=False)
        for path, old, new in (
            (self.root / "candidate.patch", "diff --git", "changed"),
            (self.run_dir / "chunk-00007.json", '"graphs": 1', '"graphs": 2'),
            (
                self.attempt / "rank-7/update-checks.json",
                '"calls": 156',
                '"calls": 155',
            ),
            (self.run_dir / "dispatch.json", "468", "467"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.check(valid=False)
        for env in (
            dict(MODE="off"),
            dict(SLURM_NTASKS="16"),
            dict(SLURM_JOB_NUM_NODES="2"),
        ):
            self.check(valid=False, **env)

    def test_complete_and_ordered_receipts(self):
        expected = [residual_trial.validate(r["proof"], crop=768) for r in checks(0)]
        proofs = suite.residual_proofs(self.plan, self.attempt)
        self.assertEqual(proofs, expected * 8)
        self.assertEqual(sum(p["verified_outputs"] for p in proofs), 29952)
        self.assertEqual(sum(p["verified_grads"] for p in proofs), 16640)
        rows = checks(7)
        partial = dict(rows[0]["proof"], verified_grads=415)
        for name, bad in (
            ("rank", [dict(rows[0], rank=6), *rows[1:]]),
            ("missing", rows[:-1]),
            ("extra", rows + [rows[-1]]),
            ("duplicate", [*rows[:-1], rows[-2]]),
            ("reversed", rows[::-1]),
            ("wrong recycle", [dict(rows[0], proof=rows[1]["proof"]), *rows[1:]]),
            ("partial gradients", [dict(rows[0], proof=partial), *rows[1:]]),
            ("foreign proof", [dict(rows[0], proof=bmm.pack_example()), *rows[1:]]),
        ):
            with (
                self.subTest(name=name),
                replaced(self.proof, self.proof.read_text(), json.dumps(bad)),
            ):
                self.check(valid=False)
        original = self.proof.rename(self.proof.with_suffix(".saved"))
        try:
            self.check(valid=False)
            self.proof.symlink_to(original)
            self.check(valid=False)
        finally:
            original.replace(self.proof)
        for name in ("residual-203.json", "bmm-checks.json"):
            extra = self.attempt / "rank-1" / name
            write(extra, rows)
            try:
                self.check(valid=False)
            finally:
                extra.unlink()

    def test_proofs_must_also_match_both_metric_logs(self):
        # The logs agree with one another but disagree with the residual trial.
        name = "metrics/rank-00007.jsonl"
        old, new = '"recycles": 3', '"recycles": 1'
        with (
            replaced(self.reference / name, old, new),
            replaced(self.run_dir / (name + ".partial"), old, new),
        ):
            self.check(valid=False)


class SlotProbeTest(_KernelProbe, unittest.TestCase):
    label = "slot"
    settings = {"slot_check": True}
    trial = tpf_slot_observer
    command = [*bmm.BmmProbeTest.command, "--slot-check"]

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_tpf_slot_observer import example as slot

        return [
            dict(step=i, rank=rank, proof=slot(r)) for i, r in enumerate(RECYCLES, 201)
        ]

    def test_placement_and_helper(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            text=True,
            capture_output=True,
            check=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_slot_probe(plan)
        self.assertEqual(plan["slot_observer_sha256"], rerun.SLOT_OBSERVER)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
        self.assertIn("-t 00:15:00", cmd)
        for delta in (
            {"slot_observer_sha256": "0" * 64},
            {"stop": 244},
            {"nodes": 2, "per_node": 4},
            {"residual_trial_sha256": rerun.RESIDUAL_TRIAL},
            {"bmm_observer_sha256": rerun.BMM_OBSERVER},
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                rerun.validate_slot_probe(plan | delta)

    def test_order_and_memory(self):
        self.check()
        rows = self.receipts(7)
        self.assertEqual(len(suite.slot_proofs(self.plan, self.attempt)), 40)
        for bad in (
            rows[:-1],
            rows[::-1],
            [dict(rows[0], proof=rows[0]["proof"] | {"min_free_bytes": 0}), *rows[1:]],
        ):
            with replaced(self.proof, self.proof.read_text(), json.dumps(bad)):
                self.check(valid=False)
        extra = self.attempt / "rank-1/residual-checks.json"
        write(extra, checks(1))
        try:
            self.check(valid=False)
        finally:
            extra.unlink()

    def test_exclusive(self):
        for flags in (
            [],
            ["--candidate-smoke", "--residual-check"],
            ["--candidate-smoke", "--bmm-probe"],
            ["--candidate-smoke", "--crop", "640"],
        ):
            result = subprocess.run([*self.command, *flags], capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
