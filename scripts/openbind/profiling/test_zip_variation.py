"""Synthetic private campaigns and anonymous cross-run loss diagnostics."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    zip_index,
    zip_norm,
    zip_variation,
)
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_index import arm as synchronous
from scripts.openbind.profiling.test_zip_receive import arm as receipt


class VariationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.selections, cls.paths, cls.roots, cls.background = [], {}, {}, []
        for number, kind in enumerate(
            (
                "wide",
                "receiver",
                "norm",
                "index",
                "receiver-2",
                "index-receiver",
                "index-receiver-2",
            ),
            1,
        ):
            folder = f"profiling/repeat-{number:08d}"
            root = cls.roots[kind] = stage / folder
            root.mkdir(parents=True)
            flag = {} if kind == "wide" else {f"zip_{kind}_pair": True}
            if kind == "receiver-2":
                flag = dict(zip_receiver_pair=True, receiver_first=True)
            background = kind.startswith("index-receiver")
            if background:
                flag = dict(
                    zip_index_pair=True,
                    zip_index_receiver=True,
                    index_first=kind.endswith("-2"),
                )
            plan = rerun.prepare(
                root,
                "S01",
                rerun.BASE,
                3 if kind == "wide" else 1,
                zip_wide_12=True,
                turbo_runtime=8399,
                **flag,
            )
            plan.update(nodes=1, per_node=8, train_seed=42)
            write(root / "plan.json", plan)
            (root / "submission").mkdir()
            ledger = []
            for i, (side, key, _) in enumerate(plan["jobs"], 1):
                # The normalization reader requires an eight-character suffix.
                job = (30000 if kind == "norm" else 100 * number) + i
                ledger.append(f"{side} {key} {job}")
                if kind == "wide":
                    # Baselines have been submitted but have no receipts here.
                    if side == "baseline":
                        continue
                    role = "wide-" + key[-1]
                    attempt, run, _ = receipt(root, key, job, 4)
                    for pattern in ("receiver", "resource-check"):
                        for file in attempt.glob(f"rank-*/{pattern}.json"):
                            file.unlink()
                elif kind in ("receiver", "receiver-2"):
                    role = "sync" if key == "clean-1" else "receiver"
                    if kind == "receiver-2":
                        role += "-2"
                    attempt, run, _ = receipt(root, key, job, 4)
                else:
                    role = kind if side == "candidate" else f"{kind}-control"
                    attempt, run, _ = synchronous(root, side, job, 4)
                    if background:
                        role = "index-receiver"
                        if side == "baseline":
                            role += "-control"
                        if kind.endswith("-2"):
                            role += "-2"
                        cls.background_arm(attempt, run, side)
                    if role == "norm":
                        path = run / "dispatch.json"
                        calls = json.loads(path.read_bytes())
                        del calls[zip_index.CALL]
                        write(path, calls | zip_norm.CALLS)
                cls.paths[role] = attempt, run
                selection = cls.background if background else cls.selections
                selection.append((folder, role, job))
            if kind == "wide":
                ledger.append("analysis compare 107")
            (root / "submission/ids").write_text("\n".join(ledger) + "\n")

    @staticmethod
    def background_arm(attempt, run, side):
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            folder.mkdir()
            row = record(rank, 200)
            row["deliveries"]["prefetch"] = 12
            write(folder / "receiver.json", row)
            write(folder / "resource-check.json", row["resources"])
        if side == "candidate":
            # An asymmetric change detects reversed signs in the second order.
            path = run / "metrics/rank-00007.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            row = next(r for r in rows if r.get("step") == 258)
            (draw,) = row["microbatches"]
            draw["grad_norm"] = row["grad_norm"] = 3.0
            draw["components"]["loss"] = row["loss"] = 0.5
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            write(run / "summary.json", compare_runs.load_run(run)[0])

    def execute(self, selections, *, newest=False):
        if newest:
            reader_order = ("index-receiver-2", "receiver-2", "norm")
        elif any(r in ("sync-2", "receiver-2") for _, r, _ in selections):
            reader_order = ("receiver-2", "norm", "index")
        else:
            reader_order = ("norm", "receiver", "index")
        sources = [str(self.roots[k] / "candidate/src") for k in reader_order]
        args = [s for f, r, j in selections for s in ("--run", f, r, str(j))]
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", *args],
            cwd=self.stage,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sources)),
            input=Path(zip_variation.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_all_roles_from_staged_packages(self):
        completed = self.execute(self.selections[:-2])
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for secret in (
            "private",
            "example",
            "repeat-",
            "sha256",
            "pilot",
            str(self.stage),
        ):
            self.assertNotIn(secret, completed.stdout)
        result = json.loads(completed.stdout)
        self.assertEqual(result["controls"], [102, 103, 106, 201, 30001, 401])
        self.assertEqual(result["treatments"], [202, 30002, 402])
        self.assertEqual(len(result["control_pairs"]), 15)
        self.assertEqual(len(result["treatment_pairs"]), 18)
        self.assertEqual(
            result["locations"],
            [
                dict(step=227, rank=2, above_clip=[103, 202], high_loss=[103, 202]),
            ],
        )
        self.assertAlmostEqual(result["control_mean_capped"]["range"], 9 / 1600)
        first = result["treatment_pairs"][0]
        self.assertEqual(first["worst_update"]["loss_delta"], 1 / 8)
        self.assertAlmostEqual(first["mean_capped_delta"], 9 / 1600)

    def test_reversed_pair_with_first_campaign_and_all_controls(self):
        completed = self.execute(self.selections)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertNotIn("index_receiver_pairs", result)
        self.assertEqual(result["controls"], [102, 103, 106, 201, 30001, 401, 502])
        self.assertEqual(result["treatments"], [202, 30002, 402, 501])
        self.assertEqual(len(result["control_pairs"]), 21)
        self.assertEqual(len(result["treatment_pairs"]), 28)
        self.assertEqual(result["locations"][0]["above_clip"], [103, 202, 501])
        self.assertEqual(result["runs"]["receiver-2"]["max_rank_loss"], 2)
        self.assertEqual(result["runs"]["receiver-2"]["top16_mean_rank_loss"], 17 / 16)
        pair = result["treatment_pairs"][-1]
        self.assertEqual((pair["control"], pair["other"]), (502, 501))
        self.assertEqual(pair["rank_loss"]["first_changed_step"], 227)
        self.assertEqual(pair["rank_loss"]["first_above_1e_4_step"], 227)
        self.assertEqual(pair["rank_loss"]["mean_absolute_delta"], 1 / 1600)
        self.assertEqual(pair["rank_loss"]["top16_mean_absolute_delta"], 1 / 16)
        self.assertEqual(pair["rank_loss"]["largest"]["rank"], 2)
        self.assertEqual(
            pair["shared_unclipped"], dict(count=1599, mean_capped_delta=0)
        )

    def test_new_import_order_preserves_original_selection(self):
        before = self.execute(self.selections)
        after = self.execute(self.selections, newest=True)
        for completed in (before, after):
            self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(before.stdout, after.stdout)

    def test_background_roles_and_signed_contrasts(self):
        for n in (2, 4):
            with self.subTest(arms=n):
                completed = self.execute(
                    self.selections + self.background[:n], newest=True
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertNotIn("private", completed.stdout)
                result = json.loads(completed.stdout)
                self.assertEqual(
                    result["controls"], [102, 103, 106, 201, 30001, 401, 502]
                )
                self.assertEqual(
                    result["treatments"],
                    [202, 30002, 402, 501] + [601, 602, 701, 702][:n],
                )
                self.assertEqual(len(result["control_pairs"]), 21)
                self.assertEqual(len(result["treatment_pairs"]), 7 * (4 + n))
                pairs = result["index_receiver_pairs"]
                self.assertEqual(
                    [(p["index_first"], p["control"], p["other"]) for p in pairs],
                    [(False, 601, 602), (True, 702, 701)][: n // 2],
                )
                for pair in pairs:
                    self.assertAlmostEqual(pair["mean_capped_delta"], 2 / 1600)
                    self.assertEqual(pair["rank_loss"]["largest"]["delta"], -0.5)
                    self.assertEqual(pair["rank_loss"]["first_changed_step"], 258)

    def test_background_requires_correct_roles_and_order(self):
        control, indexed, reversed_index, reversed_control = self.background
        old = self.selections[7][0]
        for rows in (
            [control],
            [indexed],
            [reversed_index],
            [reversed_control],
            [(control[0], "index-control", 601), (indexed[0], "index", 602)],
            [(old, control[1], 401), (old, indexed[1], 402)],
            [
                (control[0], reversed_control[1], 601),
                (control[0], reversed_index[1], 602),
            ],
            [
                (reversed_control[0], control[1], 702),
                (reversed_control[0], indexed[1], 701),
            ],
            [(control[0], control[1], 602), (control[0], indexed[1], 601)],
            [
                (reversed_index[0], reversed_index[1], 702),
                (reversed_index[0], reversed_control[1], 701),
            ],
        ):
            with self.subTest(rows=rows):
                result = self.execute([self.selections[0], *rows], newest=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_background_requires_verified_pair(self):
        root = self.roots["index-receiver-2"]
        attempt, run = self.paths["index-receiver-2"]
        baseline, _ = self.paths["index-receiver-control-2"]
        for path, old, new in (
            (
                root / "submission/ids",
                "candidate clean-1 701\nbaseline clean-1 702",
                "baseline clean-1 702\ncandidate clean-1 701",
            ),
            (root / "plan.json", '"index_first": true', '"index_first": false'),
            (baseline / "rank-0/receiver.json", '"prefetch": 12', '"prefetch": 8'),
            (attempt / "rank-7/receiver.json", '"prefetch": 12', '"prefetch": 8'),
            (attempt / "node", "private", "different"),
            (run / "dispatch.json", f'"{zip_index.CALL}": 8', f'"{zip_index.CALL}": 7'),
            (run / "dispatch.json", "{", '{"unexpected": 3,'),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                result = self.execute(
                    self.selections[:1] + self.background[2:], newest=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)

    def test_role_and_ledger_must_agree(self):
        old = self.selections[3][0]
        new = self.selections[-1][0]
        for row in (
            (old, "sync-2", 201),
            (old, "receiver-2", 202),
            (new, "sync", 502),
            (new, "receiver", 501),
            (new, "sync-2", 501),
            (new, "receiver-2", 502),
        ):
            with self.subTest(row=row):
                self.assertNotEqual(
                    self.execute([self.selections[0], row]).returncode, 0
                )
        folder = self.roots["receiver-2"]
        for name, old, new in (
            ("plan.json", '"receiver_first": true', '"receiver_first": false'),
            (
                "submission/ids",
                "candidate clean-2 501\ncandidate clean-1 502",
                "candidate clean-1 502\ncandidate clean-2 501",
            ),
        ):
            with self.subTest(name=name), replaced(folder / name, old, new):
                self.assertNotEqual(self.execute(self.selections[-2:]).returncode, 0)

    def test_partial_controls_and_order(self):
        result = zip_variation.extract(self.stage, self.selections[:2])
        self.assertEqual(result["controls"], [102, 103])
        self.assertEqual(result["treatment_pairs"], [])
        self.assertEqual(result["runs"]["wide-1"]["loss_tail_count"], 0)
        one = zip_variation.extract(self.stage, self.selections[:1])
        self.assertEqual(one["control_pairs"], [])

    def test_invalid_selections(self):
        first = self.selections[0]
        folder, role, job = first
        for selections in (
            [],
            [first, first],
            [(folder, role, job - 1)],
            [(folder, "sync", job)],
            [(folder, "wide-2", job)],
            [(folder + "/..", role, job)],
            [(str(self.stage / folder), role, job)],
        ):
            with self.subTest(rows=selections), self.assertRaises(ValueError):
                zip_variation.extract(self.stage, selections)

    def test_invalid_evidence(self):
        attempt, run = self.paths["wide-1"]
        for path, old, new in (
            (attempt / "audit.json", "audit-8047", "audit-8050"),
            (run / "verified.json", '"global_step": 400', '"global_step": 399'),
            (run / "runner.yaml", "seed: 42", "seed: 41"),
            (attempt / "zip-stream/candidate-0-44.json", '"count": 44', '"count": 43'),
            (self.roots["wide"] / "plan.json", '"train_seed": 42', '"train_seed": 43'),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                result = self.execute(self.selections[:1])
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)

    def test_shift_one_recycle_with_valid_summary(self):
        # The CPU audit excludes recycles, so the cross-run check matters.
        _, run = self.paths["wide-2"]
        metrics = run / "metrics/rank-00000.jsonl"
        summary = run / "summary.json"
        saved = summary.read_bytes()
        try:
            with replaced(metrics, '"recycles": 1', '"recycles": 2'):
                write(summary, compare_runs.load_run(run)[0])
                with self.assertRaisesRegex(ValueError, "Mismatched settings"):
                    zip_variation.extract(self.stage, self.selections[:2])
        finally:
            summary.write_bytes(saved)


class RankChangesTest(unittest.TestCase):
    def test_opposing_rank_changes_and_strict_cutoff(self):
        keys = [(step, rank) for step in range(201, 401) for rank in range(8)]
        a = dict.fromkeys(keys, 1.0)
        b = a.copy()
        a[201, 0], b[201, 1], b[201, 2] = 11.0, 12.0, 10.0
        x = dict.fromkeys(keys, 0.0)
        y = x.copy()
        x[203, 0], y[203, 7] = 1e-4, 1e-4
        x[205, 3], y[205, 4] = 3.0, 3.0
        data = zip_variation.rank_changes((a, x), (b, y))
        losses = data["rank_loss"]
        self.assertEqual(losses["count"], 1600)
        self.assertEqual(losses["changed"], 4)
        self.assertEqual(losses["above_1e_4"], 2)
        self.assertEqual(losses["first_changed_step"], 203)
        self.assertEqual(losses["first_above_1e_4_step"], 205)
        self.assertEqual(losses["max_absolute_delta"], 3.0)
        self.assertEqual(losses["largest"]["delta"], -3.0)
        self.assertAlmostEqual(losses["mean_absolute_delta"], 6.0002 / 1600)
        self.assertEqual(data["shared_unclipped"]["count"], 1598)
        self.assertAlmostEqual(data["shared_unclipped"]["mean_capped_delta"], 9 / 1598)

    def test_identical_losses_and_no_joint_unclipped_values(self):
        a = {(201, 0): 11.0}
        result = zip_variation.rank_changes((a, a), (a, a))
        self.assertEqual(
            result["shared_unclipped"], dict(count=0, mean_capped_delta=None)
        )
        for k in ("first_changed_step", "first_above_1e_4_step", "largest"):
            self.assertIsNone(result["rank_loss"][k])


if __name__ == "__main__":
    unittest.main()
