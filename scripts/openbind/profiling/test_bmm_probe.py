"""Offline BMM observation and packing checks using synthetic compiled smokes."""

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
from scripts.openbind.profiling import bmm_observer, bmm_pack_trial, rerun, suite
from scripts.openbind.profiling.test_bmm_observer import example
from scripts.openbind.profiling.test_bmm_pack_trial import example as pack_example
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_prefix import (
    chunk_rows,
    grad_rows,
    layout,
    metrics,
)


class BmmProbeTest(unittest.TestCase):
    packed = False
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--crop",
        "768",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
    ]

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
            bmm_probe=not cls.packed,
            bmm_pack_check=cls.packed,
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
                f"OF3_PREFETCH rank={rank} workers=1 depth=8 persistent=False\n"
                for rank in range(8)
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
            write(
                out / "update-checks.json",
                [dict(r, rank=rank, crop=768) for r in grad_rows()],
            )
            write(
                run / f"chunk-{rank:05d}.json",
                [dict(r, rank=rank) for r in chunk_rows(True)],
            )
        write(attempt / "rank-0/pair-layout.json", layout())
        if cls.packed:
            for rank in range(8):
                write(attempt / f"rank-{rank}/bmm-checks.json", cls.pack_rows(rank))
            cls.proof = attempt / "rank-7/bmm-checks.json"
        else:
            cls.proof = attempt / "rank-0/bmm-203.json"
            write(cls.proof, example())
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

    @staticmethod
    def pack_rows(rank):
        return [
            dict(step=step, rank=rank, proof=pack_example()) for step in range(201, 206)
        ]

    @property
    def mode(self):
        return "--bmm-pack-check" if self.packed else "--bmm-probe"

    def check(self, *, valid=True, **env):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                self.attempt / "tools/prefix.py",
                self.run_dir,
                self.audit,
                self.reference,
            ],
            cwd=self.root,
            env=self.env | env,
            text=True,
            capture_output=True,
        )
        if valid:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout),
                dict(first=201, last=205, ranks=8, matched=40),
            )
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ValueError", result.stderr)

    def test_dry_single_compiled_smoke(self):
        result = subprocess.run(
            [*self.command, self.mode, "--candidate-smoke"],
            text=True,
            capture_output=True,
            check=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_bmm_probe(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.STACK_CONTROL_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["bmm_observer_sha256"], rerun.BMM_OBSERVER)
        for key in ("bmm_trial_sha256", "bmm_pack_sha256"):
            self.assertEqual(key in plan, self.packed)
        for side in ("baseline", "candidate"):
            base = self.root / side / "src/scripts/openbind/profiling"
            self.assertEqual(rerun.sha(base / "bmm_observer.py"), rerun.BMM_OBSERVER)
            if self.packed:
                self.assertEqual(
                    rerun.sha(base / "bmm_pack_trial.py"), plan["bmm_trial_sha256"]
                )
                self.assertEqual(
                    rerun.sha(base / "check_bmm_pack.py"), plan["bmm_pack_sha256"]
                )
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
        self.assertIn("-t 00:15:00", cmd)
        self.assertEqual(
            (self.attempt / "config").read_text().strip(),
            "turbo 768 markers 202 204 205 0",
        )
        self.check()

    def test_scope(self):
        for flags in (
            [],
            ["--candidate-phases"],
            ["--candidate-smoke", "--stack-loop"],
            ["--candidate-smoke", "--bmm-probe" if self.packed else "--bmm-pack-check"],
            ["--candidate-smoke", "--stack16"],
            ["--candidate-smoke", "--experiment", "loss-compile"],
            ["--candidate-smoke", "--crop", "640"],
            ["--candidate-smoke", "--expect-call", "other"],
            ["--candidate-smoke", "--node", "a,b", "--per-node", "4"],
        ):
            with self.subTest(flags=flags):
                p = subprocess.run(
                    [*self.command, self.mode, *flags], capture_output=True
                )
                self.assertEqual(p.returncode, 2, p.stderr)
        for changes in (
            dict(bmm_observer_sha256="0" * 64),
            dict(stack_loop=True),
            dict(nodes=2, per_node=4),
            dict(rank=1),
            dict(first=202),
            dict(stop=244),
            dict(observe=1),
            dict(patch_sha256=rerun.STACK_LOOP_PATCH),
            dict(jobs=[["candidate", "candidate-smoke", "off"]]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                rerun.validate_bmm_probe(self.plan | changes)

    def test_receipt_placement_and_coverage(self):
        extras = (
            ("rank-0/bmm-203.json", "rank-1/bmm-203.json")
            if self.packed
            else ("rank-0/bmm-204.json", "rank-1/bmm-203.json")
        )
        for extra in extras:
            path = self.attempt / extra
            with self.subTest(extra=extra):
                write(path, example())
                try:
                    self.check(valid=False)
                finally:
                    path.unlink()
        original = self.proof.rename(self.proof.with_suffix(".saved"))
        try:
            self.check(valid=False)
            self.proof.symlink_to(original)
            self.check(valid=False)
        finally:
            original.replace(self.proof)
        if self.packed:
            return
        with replaced(self.proof, '"matched_sites": 8', '"matched_sites": 7'):
            self.check(valid=False)
        # A genuine layout deviation is valid evidence when reported accurately.
        changed = example()
        changed["sites"][2]["visits"][2]["calls"][1][1]["stride"] = [1, 128, 98304]
        changed["summary"].update(
            deviations={"stride": 1}, matches=False, matched_sites=7
        )
        with replaced(self.proof, self.proof.read_text(), json.dumps(changed)):
            self.check()

    def test_source_and_original_guards(self):
        observer = (
            self.root / "candidate/src/scripts/openbind/profiling/bmm_observer.py"
        )
        for path, old, new in (
            (observer, "import patch", "import patch  # changed"),
            (self.root / "candidate.patch", "diff --git", "changed"),
            (self.root / "plan.json", rerun.BMM_OBSERVER, "0" * 64),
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
            with self.subTest(env=env):
                self.check(valid=False, **env)

    def test_trace_scope_and_abort(self):
        # Exercise the actual callback lifecycle without Lightning, data or GPUs.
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
        for rank, abort in ((0, False), (7, False), (0, True)):
            out = Path(self.enterContext(tempfile.TemporaryDirectory()))
            env = dict(self.env, SLURM_PROCID=str(rank), OUT=str(out))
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
                patch.object(bmm_observer, "install") as observe,
                patch.object(bmm_pack_trial, "install") as pack,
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
                install = pack if self.packed else observe
                rows = self.pack_rows(rank) if self.packed else []
                install.return_value.close.return_value = (
                    rows[0]["proof"] if self.packed else example()
                )
                proof = out / "bmm-203.json"
                checks = out / "bmm-checks.json"
                with patch.dict(
                    callback.on_train_start.__globals__,
                    instrument=Mock(),
                    pair_smoke=Mock(),
                ):
                    callback.on_train_start(trainer, module)
                for index in range(5):
                    callback.on_train_batch_start(trainer, module, None, index)
                    count = (
                        (index + 1) if self.packed else int(rank == 0 and index >= 2)
                    )
                    self.assertEqual(
                        install.call_args_list, [call(module.model, crop=768)] * count
                    )
                    (observe if self.packed else pack).assert_not_called()
                    if index == 2 and abort:
                        callback.on_exception(trainer, module, ValueError())
                        install.return_value.remove.assert_called_once_with()
                        break
                    trainer.global_step += 1
                    callback.on_train_batch_end(trainer, module, None, None, index)
                    self.assertEqual(install.return_value.close.call_count, count)
                    self.assertEqual(
                        proof.exists(), not self.packed and rank == 0 and index >= 2
                    )
                if not abort:
                    with self.assertRaises(trace["PrefixComplete"]):
                        callback.on_train_batch_start(trainer, module, None, 5)
                    self.assertEqual(checks.exists(), self.packed)
                    if self.packed:
                        self.assertEqual(json.loads(checks.read_bytes()), rows)
                    elif rank == 0:
                        self.assertEqual(json.loads(proof.read_bytes()), example())
                self.assertEqual(install.call_count, count)


class BmmPackCheckTest(BmmProbeTest):
    packed = True

    def test_trial_digests(self):
        for field, file in (
            ("bmm_trial_sha256", "bmm_pack_trial.py"),
            ("bmm_pack_sha256", "check_bmm_pack.py"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rerun.validate_bmm_probe(self.plan | {field: "0" * 64})
            with self.subTest(missing=field), self.assertRaises(ValueError):
                rerun.validate_bmm_probe(
                    {k: v for k, v in self.plan.items() if k != field}
                )
            path = self.root / "candidate/src/scripts/openbind/profiling" / file
            with self.subTest(file=file), replaced(path, '"""', '# changed\n"""'):
                self.check(valid=False)

    def test_all_five_distinct_checks_required_on_every_rank(self):
        self.assertEqual(
            suite.bmm_proofs(self.plan, self.attempt), [pack_example()] * 40
        )
        rows = self.pack_rows(7)
        partial = dict(rows[-1]["proof"], verified_products=31)
        for name, bad in (
            ("wrong rank", [*rows[:-1], dict(rows[-1], rank=6)]),
            ("missed step", rows[:-1]),
            ("extra step", rows + [rows[-1]]),
            ("repeated step", [*rows[:-1], rows[-2]]),
            ("wrong order", rows[::-1]),
            ("wrong check", [*rows[:-1], dict(rows[-1], proof=example())]),
            ("partial proof", [*rows[:-1], dict(rows[-1], proof=partial)]),
        ):
            with (
                self.subTest(name=name),
                replaced(self.proof, self.proof.read_text(), json.dumps(bad)),
            ):
                self.check(valid=False)


if __name__ == "__main__":
    unittest.main()
