"""Local synthetic 9310 and ordered pair receipts for the stack reader."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, stack_variation
from scripts.openbind.profiling.test_bmm_rank import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_residual_fast import example as residual_proof
from scripts.openbind.profiling.test_residual_fast import rows as residual_rows
from scripts.openbind.profiling.test_stack_placement_reader import campaign


class StackVariationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.base = stage / "profiling"
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        cls.paths = {9310: ref}
        cls.folders = []
        for i, jobs in enumerate(
            ((9357, 9358), (9389, 9390), (9409, 9410), (9421, 9422))
        ):
            root = cls.base / f"repeat-{i:08d}"
            root.mkdir()
            cls.folders.append(root.name)
            plan = rerun.prepare(
                root,
                "suite",
                rerun.BASE,
                1,
                candidate="turbo",
                candidate_name="stack-compile",
                experiment="stack-compile",
                crop=768,
                shared_prefetch=8,
                turbo_runtime=8399,
                receiver_pair=i < 2,
                receiver_loop=i == 1,
                bmm_pair=i == 2,
                residual_pair=i == 3,
            )
            if i == 3:
                rerun.residual_pair_plan(plan)
            elif i == 2:
                rerun.bmm_pair_plan(plan)
            else:
                rerun.receiver_pair_plan(plan)
            write(root / "plan.json", plan)
            (root / "candidate/plan").mkdir()
            (root / "submission").mkdir()
            ledger = []
            for (_, key, _), job in zip(plan["jobs"], jobs, strict=True):
                ledger.append(f"candidate {key} {job}\n")
                cls.paths[job] = make_arm(root, ref, key, job, 4, loop=i == 1)
            (root / "submission/ids").write_text("".join(ledger))
        folder, run, _ = cls.paths[9410]
        for rank in range(8):
            write(folder / f"rank-{rank}/bmm-coverage.json", rows(rank))
            write(
                cls.paths[9422][0] / f"rank-{rank}/residual-coverage.json",
                residual_rows(rank),
            )
        # The receiver fixture has one large norm at 230/1. Also exercise
        # two opposite rank-level shifts with unchanged mean loss at 228.
        for rank, loss in ((1, 1.5), (2, 0.5)):
            path = run / f"metrics/rank-{rank:05d}.jsonl"
            events = list(map(json.loads, path.read_text().splitlines()))
            row = events[28]
            (draw,) = row["microbatches"]
            row["loss"] = draw["components"]["loss"] = loss
            row["grad_norm"] = draw["grad_norm"] = 4
            path.write_text("".join(json.dumps(r) + "\n" for r in events))
        write(run / "summary.json", compare_runs.load_run(run)[0])
        cls.source = subprocess.check_output(
            [sys.executable, "-B", "-S", stack_variation.__file__, "--emit-reader"],
            text=True,
        )

    def execute(self, folders, source=-1):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-X",
                "pycache_prefix=/dev/null",
                "-",
                *folders,
            ],
            cwd=self.base,
            env=dict(os.environ, PYTHONPATH=f"{self.folders[source]}/candidate/src"),
            input=self.source,
            text=True,
            capture_output=True,
        )

    def test_incremental_from_packed_source(self):
        # SHA-256 of the original reader's complete synthetic stdout.
        previous = (
            "fbb90294dfc7a86214b8b5dbe0bd2e17a0e71e6c0d97ca2c506213a57949e11e",
            "a5ab76d0049bbeea8c29060b5a6112c2fe479cbc9c2458323d496d1738b1fc7b",
            "8cf52638a44181c1965aab6a78a8fb100460920bc389b1edcbcc36d2cd95c01a",
        )
        for n, digest in enumerate(previous, 1):
            with self.subTest(n=n):
                out = self.execute(self.folders[:n], source=2)
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertEqual(
                    hashlib.sha256(out.stdout.encode()).hexdigest(), digest
                )
                for secret in (
                    "private",
                    "repeat-",
                    "example",
                    str(self.base),
                    "sha256",
                ):
                    self.assertNotIn(secret, out.stdout)
                data = json.loads(out.stdout)
                self.assertEqual(
                    data["controls"], [9310, 9357, 9409][: 2 + int(n == 3)]
                )
                self.assertEqual(len(data["runs"]), 1 + n * 2)
                self.assertEqual(len(data["within_pairs"]), n)
                self.assertEqual(data["control_mean_capped"]["range"], 0)
        self.assertEqual(data["treatments"], [9358, 9389, 9390, 9410])
        self.assertEqual(len(data["control_pairs"]), 3)
        self.assertEqual(len(data["treatment_pairs"]), 12)
        self.assertEqual(
            data["locations"],
            [
                dict(step=228, rank=1, above_clip=[], high_loss=[9410]),
                dict(step=230, rank=1, above_clip=[9358, 9390], high_loss=[9358, 9390]),
            ],
        )
        receiver, loop, packed = data["within_pairs"]
        self.assertEqual((loop["control"], loop["other"]), (9389, 9390))
        for item in (receiver, loop):
            self.assertAlmostEqual(item["mean_capped_delta"], 9 / 1600)
            self.assertEqual(item["shared_unclipped"]["count"], 1599)
            self.assertEqual(item["shared_unclipped"]["mean_absolute_norm_delta"], 0)
        self.assertEqual(packed["mean_absolute_loss_delta"], 0)
        self.assertEqual(packed["rank_loss"]["changed"], 2)
        self.assertEqual(packed["rank_loss"]["first_changed_step"], 228)
        self.assertEqual(
            packed["shared_unclipped"]["mean_absolute_loss_delta"], 1 / 1600
        )
        self.assertEqual(packed["shared_unclipped"]["mean_capped_delta"], 6 / 1600)

    def test_all_from_residual_source(self):
        tools = (
            self.base / self.folders[-1] / "candidate/src/scripts/openbind/profiling"
        )
        self.assertFalse((tools / "bmm_rank.py").exists())
        out = self.execute(self.folders)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout)
        self.assertEqual(data["controls"], [9310, 9357, 9409, 9421])
        self.assertEqual(data["treatments"], [9358, 9389, 9390, 9410, 9422])
        self.assertEqual(len(data["control_pairs"]), 6)
        self.assertEqual(len(data["treatment_pairs"]), 20)
        self.assertEqual(len(data["within_pairs"]), 4)
        plain, fused = data["runs"]["plain"], data["runs"]["fused"]
        self.assertEqual((plain["job"], fused["job"]), (9421, 9422))
        last = data["within_pairs"][-1]
        self.assertEqual((last["control"], last["other"]), (9421, 9422))
        self.assertEqual(last["shared_unclipped"]["count"], 1600)
        self.assertEqual(data, stack_variation.extract(self.base, self.folders))
        for secret in ("private", "repeat-", "example", str(self.base), "sha256"):
            self.assertNotIn(secret, out.stdout)

    def test_reject_unknown_or_unordered_campaigns(self):
        a, b, c, d = self.folders
        for bad in (
            [],
            [a, a],
            [a, b, c, c],
            ["../" + a],
            [str(self.base / a)],
            [b],
            [a, c],
            [a, b, d, c],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stack_variation.extract(self.base, bad)

    def test_wrong_variant_even_with_matching_job_ids(self):
        root = self.base / self.folders[1]
        ledger = root / "submission/ids"
        text = ledger.read_text()
        changed = text.replace("9389", "9357").replace("9390", "9358")
        with (
            replaced(ledger, text, changed),
            self.assertRaisesRegex(ValueError, "variant"),
        ):
            stack_variation.extract(self.base, [root.name])

    def test_valid_proof_for_the_wrong_draw(self):
        # The proof is internally consistent on all ranks. Only a comparison
        # with the actual per-rank schedule can reject the altered first draw.
        with ExitStack() as changes:
            for rank in range(8):
                path = self.paths[9422][0] / f"rank-{rank}/residual-coverage.json"
                changes.enter_context(
                    replaced(
                        path,
                        json.dumps(residual_proof()),
                        json.dumps(residual_proof(2)),
                    )
                )
            with self.assertRaisesRegex(ValueError, "ordered recycle schedule"):
                stack_variation.extract(self.base, self.folders)

    def test_missing_or_inconsistent_evidence(self):
        for path, old, new in (
            (
                self.paths[9310][1] / "dispatch.json",
                '"turbo_attention": 360',
                '"turbo_attention": 361',
            ),
            (
                self.paths[9358][0] / "rank-0/receiver.json",
                '"ordinal": 200',
                '"ordinal": 199',
            ),
            (
                self.paths[9357][1] / "chunk-00007.json",
                '"height": 3997',
                '"height": 3998',
            ),
            (self.paths[9358][0] / "node", "private", "other"),
            (
                self.paths[9389][1] / "dispatch.json",
                f'"{rerun.CLIP_CALL}": 1',
                f'"{rerun.CLIP_CALL}": 0',
            ),
            (
                self.paths[9410][0] / "rank-0/bmm-coverage.json",
                '"step": 400',
                '"step": 399',
            ),
            (
                self.paths[9422][0] / "rank-6/residual-coverage.json",
                '"step": 400',
                '"step": 399',
            ),
            (self.paths[9421][0] / "node", "private", "other"),
            (
                self.paths[9422][1] / "chunk-00002.json",
                '"height": 3992',
                '"height": 3993',
            ),
        ):
            with self.subTest(name=path.name), replaced(path, old, new):
                out = self.execute(self.folders)
                self.assertNotEqual(out.returncode, 0)
                self.assertFalse(out.stdout)
                self.assertEqual(
                    out.stderr.strip(), "Invalid or incomplete stack variation evidence"
                )
