"""Offline checks for the two different source trees on the 9662 schedule."""

import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_index_seed_pair as pair
from scripts.openbind.profiling import test_stack_seed_evidence as fixture
from scripts.openbind.profiling.test_graph_depth import write


class IndexSchedule(unittest.TestCase):
    def test_plan(self):
        stage = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        receipt = pair.audit._load(stage / "stack-seed43-parent.json")
        self.assertEqual(pair.audit._hash(receipt, canonical=True), pair.DIGEST)
        self.assertEqual(receipt["parent_job"], pair.PARENT)
        with (
            patch.multiple(
                pair,
                RANK="a" * 64,
                RECEIVER="b" * 64,
                LAUNCHER="c" * 64,
                HELPERS="d" * 64,
            ),
            patch.object(
                pair.original,
                "SMOKE",
                "profiling/repeat-ih3aUJq7/candidate/runs/compare-turbo-768-9721",
            ),
        ):
            plan = fixture.plan() | pair.original.fields()
            del plan["receiver_loop"]
            plan.update(
                parent_job=pair.PARENT,
                seed_receipt_sha256=pair.DIGEST,
                stack_index_rank_sha256=pair.RANK,
                receiver_sha256=pair.RECEIVER,
                launcher_sha256=pair.LAUNCHER,
                name="stack-compile",
                backend="turbo",
                reference=rerun.BASE,
                candidate_head=rerun.BASE,
                expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
                phase_probe_reference=rerun.PHASE_PROBE_REFERENCE,
                observe=1,
                rank=0,
                first=233,
                last=237,
                stop=400,
                manifests={
                    "candidate/core": rerun.STACK_INDEX_CORE,
                    "baseline/core": rerun.PHASE_CORE,
                    "baseline/helpers": "e" * 64,
                    "candidate/helpers": "e" * 64,
                },
            )
            pair.validate_plan(plan)
            for key, wrong in (
                ("receiver_loop", False),
                ("parent_job", 8051),
                ("audit_job", 8050),
                ("audit384_job", 9634.0),
                ("train_seed", 42),
                ("seed_receipt_sha256", "0" * 64),
                ("stack_index_reference", "other"),
                ("stack_index_rank_sha256", pair.original.RANK),
                ("patch_sha256", "1" * 64),
                ("jobs", plan["jobs"][::-1]),
                (
                    "manifests",
                    plan["manifests"] | {"baseline/core": rerun.STACK_CONTROL_CORE},
                ),
            ):
                with self.subTest(key), self.assertRaises(ValueError):
                    pair.validate_plan(plan | {key: wrong})

    def test_dispatch(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        _, run = fixture.fixture(stage)
        common = fixture.calls()
        del common[rerun.CLIP_CALL]
        trial = common | pair.FIRST | {rerun.INDEX_CALL: 24, pair.BATCH_CALL: 12}
        control, indexed = pair.KEYS
        with patch.object(pair, "validate_plan"):
            write(run / "dispatch.json", trial)
            calls, heights = pair._dispatch({}, indexed, run)
            self.assertEqual(calls, common)
            self.assertEqual(list(map(len, heights)), [200] * 8)
            with self.assertRaises(ValueError):
                pair._dispatch({}, control, run)
            for k, v in (
                (rerun.INDEX_CALL, 7),
                (pair.BATCH_CALL, 12.0),
                (pair.BATCH_CALL, 3),
                ("first_index_groups", 4),
                ("first_index_completed", 0),
                ("first_index_splits", 24.0),
                (rerun.CLIP_CALL, 1),
                ("turbo_attention", 360),
            ):
                write(run / "dispatch.json", trial | {k: v})
                with self.subTest(k, v=v), self.assertRaises(ValueError):
                    pair._dispatch({}, indexed, run)
            baseline = run.parents[2] / "baseline"
            run.parents[1].rename(baseline)
            run = baseline / "runs" / run.name
            write(run / "dispatch.json", common | pair.FIRST)
            self.assertEqual(pair._dispatch({}, control, run), (common, heights))
            write(run / "dispatch.json", trial)
            with self.assertRaises(ValueError):
                pair._dispatch({}, control, run)

    def test_first_draw(self):
        for i, key in enumerate(pair.KEYS):
            self._check_first_draw(i, key)

    def _check_first_draw(self, i, key):
        calls = Counter()
        src = SimpleNamespace()

        def split():
            if i:
                calls[rerun.INDEX_CALL] += 1

        name = rerun.INDEX_CALL.split(":")[1] if i else "split_feats_by_id"
        setattr(src, name, split)

        def original(optimal_mol_permutation):
            for _ in optimal_mol_permutation:
                getattr(src, name)()
                getattr(src, name)()
                if i:
                    calls[pair.BATCH_CALL] += 1
            return "ok"

        src.get_final_atom_permutation_index = original
        with ExitStack() as stack:
            callback = SimpleNamespace(
                stack=stack,
                counts=calls,
                expected=[],
                record=lambda k: calls.update([k]),
            )
            pair.observe_first(callback, src, bool(i))
            self.assertEqual(src.get_final_atom_permutation_index(range(12)), "ok")
            self.assertIs(getattr(src, name), split)
            self.assertEqual(
                pair.counts(calls, key),
                dict(pair.FIRST, first_index_calls=24 * i, first_batch_checks=12 * i),
            )
            src.get_final_atom_permutation_index(optimal_mol_permutation=range(12))
            with self.assertRaises(ValueError):
                pair.counts(calls, key)
        self.assertIs(src.get_final_atom_permutation_index, original)


class IndexTimings(unittest.TestCase):
    def setUp(self):
        self.stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = self.root = self.stage / "profiling/repeat-00000001"
        self.jobs = (9800, 9801)
        (root / "submission").mkdir(parents=True)
        self.ledger = root / "submission/ids"
        rows, self.folders, self.runs = [], [], []
        epochs = [dict(epoch=k, samples=1600) for k in (0, 1)]
        self.checked = dict(audit768_sha256=pair.audit._hash(epochs, canonical=True))
        for key, job in zip(pair.KEYS, self.jobs, strict=True):
            side = pair.side(key)
            rows.append(f"{side} {key} {job}\n")
            folder = root / side / f"turbo-768-off.job{job}"
            folder.mkdir(parents=True)
            (root / side / "plan").mkdir()
            (root / side / "plan" / key).write_text(str(folder))
            run = root / side / f"runs/compare-turbo-768-{job}"
            (folder / "run").write_text(str(run))
            write(folder / "audit.json", dict(epochs=epochs))
            self.folders.append(folder)
            self.runs.append(run)
        self.ledger.write_text("".join(rows))

    def test_preflight(self):
        plan = dict(parent_job=pair.PARENT)
        write(self.root / "plan.json", plan)
        ref = (None, (None, None, pair.evidence._ARCHIVE, None))
        with (
            patch.object(pair, "stage") as stage,
            patch.object(pair.original, "references", return_value=ref) as original,
            patch.object(pair, "inputs", return_value=self.checked) as inputs,
        ):
            self.assertEqual(pair.preflight(self.root, self.stage), plan)
            stage.assert_called_once_with(self.root, plan)
            original.assert_called_once_with(self.stage)
            inputs.assert_called_once_with(self.stage, plan)
            original.return_value = None, (None, None, {}, None)
            with self.assertRaises(ValueError):
                pair.preflight(self.root, self.stage)

    def test_order(self):
        for jobs in ((9801, 9800), (9800.0, 9801), (9800, 9802)):
            with self.subTest(jobs), self.assertRaises(ValueError):
                pair.extract(self.root, *jobs)
        self.ledger.write_text(self.ledger.read_text().replace("baseline", "candidate"))
        with self.assertRaises(ValueError):
            pair.extract(self.root, *self.jobs)

    def test_pending_and_final(self):
        reference = object()

        def arm(root, plan, key, job, control, identity, *, pending):
            self.assertIs(control, reference)
            self.assertEqual(identity, "validated control")
            return dict(job=job), control, "worker", []

        with (
            patch.object(pair, "_preflight", return_value=({}, self.checked, {})),
            patch.object(pair.compare_runs, "load_run", return_value=reference),
            patch.object(pair, "_control_identity", return_value="validated control"),
            patch.object(pair, "_schedule") as schedule,
            patch.object(pair.original, "_arm", side_effect=arm) as read,
            patch.object(pair.original, "_comparison", return_value={}) as compare,
        ):
            pair.postcheck(self.runs[0], self.folders[0], pair.KEYS[0])
            self.assertEqual(read.call_count, 1)
            self.assertEqual(
                read.call_args.kwargs["pending"], (self.runs[0], self.folders[0])
            )
            compare.assert_not_called()
            pair.postcheck(self.runs[1], self.folders[1], pair.KEYS[1])
            self.assertEqual(read.call_count, 3)
            self.assertEqual(
                read.call_args.kwargs["pending"], (self.runs[1], self.folders[1])
            )
            self.assertEqual(schedule.call_count, 3)
            row = pair.extract(self.root, *self.jobs)
            self.assertEqual(row["control"]["job"], row["reference_job"])
            self.assertEqual(row["indexed"]["job"], 9801)
            self.assertEqual(
                (row["dispatch_reference"], row["smoke_job"]), (9310, 9721)
            )
            self.assertNotIn("receiver_loop", row)
            write(self.folders[1] / "audit.json", {"epochs": []})
            with self.assertRaisesRegex(ValueError, "Changed CPU audit"):
                pair.extract(self.root, *self.jobs)
