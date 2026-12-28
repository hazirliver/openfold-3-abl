"""Offline contract checks for the second projection timing pair."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, stack_index_pair
from scripts.openbind.profiling import stack_tri_seed_pair as pair
from scripts.openbind.profiling.test_stack_seed_evidence import plan as seed_plan


class Plan(unittest.TestCase):
    def test_parent_and_schedule(self):
        path = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        data = pair.audit._load(path / "stack-seed43-parent.json")
        self.assertEqual(pair.audit._hash(data, canonical=True), pair.DIGEST)
        self.assertEqual(data["parent_job"], pair.PARENT)
        recycles = [[int(k)] * 8 for k in pair.audit.SCHEDULE[200:]]
        self.assertEqual(pair.audit._hash(recycles), data["recycles_sha256"])
        self.assertEqual(sum(map(sum, recycles)), 8 * 317)
        self.assertEqual(104 * (8 * 317 + 2 * 1600), 596544)

    def test_original_contract_and_new_pins(self):
        # Model the staged projection fields while retaining the real joint
        # and standard-optimizer validators on all unchanged parameters.
        fields = dict(pair.original.fields(), joint_smoke_job=9712)
        p = seed_plan()
        del p["receiver_loop"]
        p.update(fields)
        p.update(
            parent_job=pair.PARENT,
            seed_receipt_sha256=pair.DIGEST,
            joint_rank_sha256="a" * 64,
            receiver_sha256="b" * 64,
            launcher_sha256="c" * 64,
            name="stack-compile",
            backend="turbo",
            reference=rerun.BASE,
            candidate_head=rerun.BASE,
            changes={
                rerun.EXPERIMENTS["stack-compile"]: [
                    rerun.CHUNK_BASE,
                    rerun.CHUNK_SOURCE,
                ]
            },
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
            phase_probe_reference=rerun.PHASE_PROBE_REFERENCE,
            observe=1,
            rank=0,
            first=233,
            last=237,
            stop=400,
            patch_sha256=rerun.STACK_PLACEMENT_PATCH,
            manifests={
                "candidate/core": rerun.PHASE_CORE,
                "baseline/core": rerun.STACK_CONTROL_CORE,
                "baseline/helpers": "e" * 64,
                "candidate/helpers": "e" * 64,
            },
        )
        with (
            patch.object(pair.evidence, "_plan"),
            patch.object(pair.original, "fields", return_value=fields),
            patch.multiple(
                pair,
                RANK="a" * 64,
                RECEIVER="b" * 64,
                LAUNCHER="c" * 64,
                HELPERS="d" * 64,
            ),
        ):
            pair.validate_plan(p)
            for name, value in (
                ("receiver_loop", False),
                ("train_seed", 42),
                ("parent_job", 8051),
                ("audit_job", 8050),
                ("audit384_job", 9634.0),
                ("seed_receipt_sha256", "0" * 64),
                ("joint_rank_sha256", "0" * 64),
                ("receiver_sha256", rerun.RECEIVER_SHA256),
                ("launcher_sha256", "0" * 64),
                ("joint_smoke_job", 9571),
                ("jobs", p["jobs"][::-1]),
                ("expected_calls", [*p["expected_calls"], rerun.CLIP_CALL]),
                ("stop", 244),
                ("shared_prefetch", 12),
                ("manifests", p["manifests"] | {"candidate/core": "2" * 64}),
            ):
                with self.subTest(name), self.assertRaises(ValueError):
                    pair.validate_plan(p | {name: value})


class Reader(unittest.TestCase):
    def setUp(self):
        self.stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.stage / "profiling/repeat-00000001"
        self.reference = self.stage / rerun.PHASE_PROBE_REFERENCE
        self.jobs = (9800, 9801)
        self.plan = dict(parent_job=pair.PARENT)
        self.control = (dict(provenance={}), {}, {}, [], {})
        self.calls = pair.evidence.project(pair.evidence._ARCHIVE)
        self.heights = [[1000 + r] * 200 for r in range(8)]
        epochs = [dict(epoch=k, samples=1600) for k in (0, 1)]
        self.checked = dict(
            heights_sha256=pair.audit._hash(self.heights),
            audit768_sha256=pair.audit._hash(epochs, canonical=True),
        )
        (self.root / "submission").mkdir(parents=True)
        (self.root / "candidate/plan").mkdir(parents=True)
        ids = []
        self.folders = []
        self.runs = []
        for key, job in zip(pair.KEYS, self.jobs, strict=True):
            ids.append(f"candidate {key} {job}\n")
            folder = self.root / "candidate" / f"turbo-768-off.job{job}"
            folder.mkdir()
            self.folders.append(folder)
            run = self.root / "candidate/runs" / f"compare-turbo-768-{job}"
            self.runs.append(run)
            (folder / "run").write_text(str(run))
            (folder / "audit.json").write_text(json.dumps(dict(epochs=epochs)))
            (self.root / "candidate/plan" / key).write_text(str(folder))
        (self.root / "submission/ids").write_text("".join(ids))
        self.schedule = self.enterContext(patch.object(pair, "_schedule"))
        self.enterContext(
            patch.object(pair.compare_runs, "load_run", return_value=self.control)
        )
        self.evidence = self.enterContext(
            patch.object(pair.evidence, "receiver_evidence")
        )
        self.evidence.return_value = (self.calls, self.heights)

    def test_postcheck(self):
        with (
            patch.object(pair, "validate_plan"),
            patch.object(pair, "inputs", return_value=self.checked),
        ):

            def check():
                pair.postcheck(self.plan, self.runs[0], self.reference)

            ref = (pair.evidence._ARCHIVE, [])
            self.evidence.side_effect = [ref, (self.calls, self.heights)]
            check()
            self.schedule.assert_called_once_with(self.control, self.reference)
            for altered in ((self.calls, []), (pair.evidence._ARCHIVE, self.heights)):
                self.evidence.side_effect = [ref, altered]
                with self.assertRaises(ValueError):
                    check()
            with self.assertRaises(ValueError):
                pair.postcheck(self.plan, self.runs[0], self.runs[1])

    def test_preflight(self):
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        self.evidence.return_value = (pair.evidence._ARCHIVE, [])
        with (
            patch.object(pair, "stage") as verify,
            patch.object(pair.original, "_smoke") as smoke,
            patch.object(pair, "inputs", return_value=self.checked) as inputs,
            patch.object(rerun, "sha", return_value=rerun.PHASE_CORE) as sha,
        ):
            self.assertEqual(pair.preflight(self.root, self.stage), self.plan)
            verify.assert_called_once_with(self.root, self.plan)
            smoke.assert_called_once_with(self.stage)
            inputs.assert_called_once_with(self.stage, self.plan)
            sha.assert_called_once_with(self.reference.parents[1] / "preflight/core")
            self.evidence.assert_called_once_with(
                self.plan, self.reference, reference=True
            )
            with self.assertRaisesRegex(ValueError, "independent stage"):
                pair.preflight(self.root, self.stage / "other")
            sha.return_value = "bad"
            with self.assertRaisesRegex(ValueError, "compiled reference source"):
                pair.preflight(self.root, self.stage)

    def test_manifest_excludes_only_reader(self):
        helpers = self.root / "candidate/preflight/helpers"
        helpers.parent.mkdir()
        row = f"{rerun.sha(Path(pair.__file__))}  {pair.TOOL}\n"
        payload = f"{'a' * 64}  some/file\n"
        digest = pair.hashlib.sha256(payload.encode()).hexdigest()
        with (
            patch.object(pair, "validate_plan"),
            patch.object(pair.graph, "sources") as verify,
            patch.object(pair, "HELPERS", digest),
        ):
            for text in (row + row + payload, payload, row + payload + "extra\n"):
                helpers.write_text(text)
                with self.assertRaisesRegex(ValueError, "seed helper"):
                    pair.stage(self.root, self.plan)
            self.assertEqual(verify.call_count, 3)

    def test_order(self):
        for jobs in (
            self.jobs[::-1],
            (9712, 9801),
            (9800, 9800),
            (9800, 9802),
            (9800.0, 9801),
        ):
            with self.subTest(jobs), self.assertRaises(ValueError):
                pair.extract(self.root, *jobs)
        (self.root / "submission/profiles").touch()
        with self.assertRaises(ValueError):
            pair.extract(self.root, *self.jobs)

    def test_within_seed_reference(self):
        def arm(root, plan, key, job, reference, identity):
            self.assertIs(reference, self.control)
            self.assertEqual(identity, ("config", "valid", self.calls, self.heights))
            self.assertEqual(key, pair.KEYS[self.jobs.index(job)])
            return dict(job=job), self.control, "node", {}

        with (
            patch.object(
                pair, "_preflight", return_value=(self.plan, self.checked, self.calls)
            ),
            patch.object(pair.stack_placement, "runner", return_value="config"),
            patch.object(
                pair.stack_placement, "training", return_value=("valid", 0, {})
            ),
            patch.object(pair.original, "_arm", side_effect=arm),
            patch.object(stack_index_pair, "_comparison", return_value={}),
        ):
            result = pair.extract(self.root, *self.jobs)
            self.assertEqual(result["reference_job"], 9800)
            self.assertEqual(result["dispatch_reference"], 9310)
            self.assertEqual(result["smoke_job"], 9712)
            self.assertEqual(result["tiles"]["job"], 9801)
            self.assertNotIn("receiver_loop", result)
            self.assertEqual(self.schedule.call_count, 3)
            (self.folders[1] / "audit.json").write_text('{"epochs":[]}')
            with self.assertRaisesRegex(ValueError, "Changed CPU audit"):
                pair.extract(self.root, *self.jobs)
