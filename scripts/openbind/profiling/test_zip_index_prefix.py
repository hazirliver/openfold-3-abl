"""Exercise the isolated 384-token integer probe with a local scheduler stub."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import zip_index_prefix as trial
from scripts.openbind.profiling.test_stack_prefix import metrics


def module(path):
    spec = importlib.util.spec_from_file_location(f"{__package__}.{path.stem}", path)
    output = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(output)
    return output


def records(rank):
    original = trial.reference()["checks"][5 * rank : 5 * rank + 5]
    checks, intervals = [], []
    for row in original:
        step = row["step"]
        checks.append(
            dict(
                row,
                batch_calls=row["helpers"] // 2,
                batch_fallbacks=0,
                batch_tables=row["groups"] // 2,
                batch_groups=row["groups"] // 2,
            )
        )
        pairs = []
        if step > 201:
            for i in range(2):
                order = ["stock", "batched"]
                if (rank + step + i) % 2:
                    order.reverse()
                pairs.append(
                    dict(order=order, ns={k: 20 if k == "stock" else 10 for k in order})
                )
        intervals.append(
            dict(rank=rank, step=step, unchanged=True, device="cuda", rounds=pairs)
        )
    return checks, intervals


class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        top = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        tools = cls.tools = trial.stage(top / "checkout")
        rerun = module(tools / "rerun.py")
        root = cls.root = top / "campaign"
        root.mkdir()
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            candidate="cueq",
            turbo_runtime=8399,
            candidate_name="group-index",
            experiment="group-index",
            shared_prefetch=8,
            shared_readinto=True,
            expected=[rerun.INDEX_CALL],
        )
        plan.update(
            case="candidate-smoke",
            backend="cueq",
            first=203,
            last=203,
            stop=205,
            jobs=[["candidate", "candidate-smoke", "markers"]],
            nodes=1,
            per_node=8,
            train_seed=42,
        )
        for k in ("pairs", "arms", "seeds"):
            plan.pop(k, None)
        trial.verify_plan(plan)
        (root / "plan.json").write_text(json.dumps(plan))
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-smoke").read_text().strip()
        )
        run = root / "candidate/runs/compare-cueq-384-100"
        ref = root / "runs/compare-cueq-384-8053"
        audit = root / "audit-8050"
        for folder in (run / "metrics", ref / "metrics", audit):
            folder.mkdir(parents=True)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
                for r in range(8)
            )
        )
        counters = trial.reference()["calls"] | {
            "_attention": 818,
            "_combine_projections": 48,
        }
        (run / "dispatch.json").write_text(json.dumps(counters, sort_keys=True) + "\n")
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            metrics(rank, audit, ref, run, False, crop=384)
            checks, intervals = records(rank)
            (out / "update-checks.json").write_text(json.dumps(checks))
            (out / "index-times.json").write_text(json.dumps(intervals))
        env = cls.env = dict(
            PYTHONPATH=str(root / "candidate/src"),
            PAIR_ROOT=str(root),
            STAGE=str(root),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            STOP="205",
            ARM="cueq",
            OF3_TRIANGLE_BACKEND="cueq",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            PARENT="parent-cueq-384-8051",
            SLURM_JOB_NUM_NODES="1",
            SLURM_NTASKS="8",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="8",
        )
        args = [sys.executable, "-BS", attempt / "tools/prefix.py", run, audit, ref]
        completed = subprocess.run(
            args, cwd=root, env=env, text=True, capture_output=True
        )
        if completed.returncode:
            raise ValueError(completed.stderr)
        (attempt / "prefix.json").write_text(completed.stdout)
        (attempt / "run").write_text(str(run))
        (attempt / "partial-verified").touch()

    def reader(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", "100"],
            input=trial.emit(),
            env=self.env,
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def test_dry(self):
        trial.prior()
        with patch("builtins.print"):
            trial.launch(self.tools, "worker-10", "dry")
        with self.assertRaises(ValueError):
            trial.launch(self.tools, "worker-11", "submit")
        for key, value in (
            ("crop", 768),
            ("stop", 400),
            ("shared_prefetch", 12),
            ("nodes", 2),
        ):
            with self.assertRaises(ValueError):
                trial.verify_plan(self.plan | {key: value})

    def test_readback(self):
        result = self.reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["job"], 100)
        data["job"] = 10055
        self.assertIs(trial.validate(data, 10055), data)
        self.assertIn("| All | 32 |", trial.report(data, 10055))
        self.assertIn("100.00%", trial.report(data, 10055))
        for counts in (
            trial.reference()["calls"],
            data["calls"] | {"_attention": 817},
            data["calls"] | {"_combine_projections": 47},
            data["calls"] | {"extra": 1},
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                trial.validate(data | {"calls": counts}, 10055)
        timed = deepcopy(data)
        for event, check in zip(timed["intervals"], timed["checks"], strict=True):
            for pair in event["rounds"]:
                us = 210 if pair["order"][0] == "stock" else 240
                pair["ns"]["stock"] = 10 + check["batch_tables"] * us * 1000
        self.assertIn(
            "210.00 µs/table with stock first and 240.00 µs/table",
            trial.report(timed, 10055),
        )
        for n in (1, 187):
            broken = deepcopy(data)
            broken["checks"][1].update(batch_tables=n, batch_groups=n)
            with self.assertRaises(ValueError):
                trial.validate(broken, 10055)
        fallback = deepcopy(data)
        row = fallback["checks"][1]
        row.update(batch_groups=0, batch_calls=0, batch_fallbacks=1)
        self.assertIs(trial.validate(fallback, 10055), fallback)
        row["batch_tables"] = 0
        with self.assertRaises(ValueError):
            trial.validate(fallback, 10055)
        with self.assertRaises(ValueError):
            trial.validate(data, 10056)
        for path, change in [
            (("intervals", 2, "rank"), 2),
            (("intervals", 4, "rounds", 1, "order"), []),
            (("checks", 1, "indices"), 4),
            (("intervals", 2, "unchanged"), 1),
            (("intervals", 0, "rounds"), [{}]),
            (("intervals", 3, "rounds", 0, "ns", "batched"), False),
            (("checks", 0, "batch_groups"), 0),
            (("calls", "_cueq_triangle_mult"), 1),
        ]:
            row = copy = deepcopy(data)
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = change
            with self.subTest(path=path), self.assertRaises(ValueError):
                trial.validate(copy, 10055)

    def test_missing(self):
        path = self.attempt / "rank-2/index-times.json"
        saved = path.read_text()
        try:
            path.unlink()
            self.assertNotEqual(self.reader().returncode, 0)
        finally:
            path.write_text(saved)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("biotite"),
        "Requires OpenFold3 dependencies",
    )
    def test_dispatch_and_repeats(self):
        import torch

        from openfold3.core import utils
        from scripts.openbind.profiling import check_group_index as probe

        hook = module(self.tools / "verify_group_index.py")
        src = self.root / "candidate/src" / hook._SOURCE
        candidate = module(src)
        trainer = SimpleNamespace(global_rank=3, global_step=200)
        prior_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prior_threads)
        torch.set_num_threads(2)
        with (
            patch.dict(os.environ, PAIR_ROOT=str(self.root)),
            patch.object(utils, "permutation_alignment", candidate),
            patch.object(hook, "_publish") as writer,
        ):
            rows = hook.install(None, trainer)
            for i in range(5):
                trainer.global_step = 200 + i
                batch, expected = probe.fixture(
                    384, "sorted" if i % 2 else "unsorted", "cpu"
                )
                original = deepcopy(batch)
                actual = candidate.get_final_atom_permutation_index(**batch)
                probe.exact(actual, expected)
                probe.exact(batch, original)
            self.assertEqual(hook.validate(rows, 3)["indices"], 22080)
            writer.assert_called_once()
            paired = writer.call_args.args[0]
            self.assertEqual([len(r["rounds"]) for r in paired], [0, 2, 2, 2, 2])
            self.assertEqual(paired[1]["rounds"][0]["order"], ["batched", "stock"])
            # Exercise a real changed input after exact outputs to ensure
            # the observer rejects it even if a later call might restore it.
            values = dict(x=torch.arange(4))
            state = hook._snapshot(((), values))

            def mutate(x):
                x[1] = 0
                return expected

            with self.assertRaisesRegex(ValueError, "input mutation"):
                hook._repeat(
                    202,
                    0,
                    mutate,
                    mutate,
                    (),
                    values,
                    expected,
                    None,
                    state,
                    lambda d: None,
                    probe.exact,
                )
