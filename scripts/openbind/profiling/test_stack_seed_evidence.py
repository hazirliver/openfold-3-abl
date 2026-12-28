"""Exercise the seed-43 dispatch projection and independent CPU shape checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_evidence as evidence
from scripts.openbind.profiling.test_graph_depth import replaced, write


def plan():
    return dict(
        case="stack-adds-pair",
        experiment="stack-compile",
        receiver_loop=True,
        train_seed=43,
        nodes=1,
        per_node=8,
        parent_job=9636,
        audit384_job=9634,
        audit_job=9635,
        candidate_backend="turbo",
        crop=768,
        shared_prefetch=8,
        turbo_runtime=8399,
        loader_sha256=rerun.READER_LOADERS[8],
        chunk_sha256=rerun.CHUNK_SHA256,
        chunk_dispatch_sha256=rerun.STACK_HOOKS,
        hybrid_sha256=rerun.HYBRID_SHA256,
        direct_sha256=rerun.DIRECT_SHA256,
        grad_sha256=rerun.GRAD_SHA256,
        norm_sha256=rerun.NORM_SHA256,
        stack_norm_sha256=rerun.STACK_NORM,
        expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL],
    )


def calls(*, reference=False):
    counts = dict(
        _attention=818 if reference else 914,
        _combine_projections=16,
        _cueq_triangle_attn=16,
        turbo_attention=360 if reference else 600,
        turbo_trimul=360 if reference else 600,
        turbo_trimul_fallback=16,
    )
    counts.update(
        {
            rerun.GRAD_CALL: 468 if reference else 780,
            rerun.NORM_CALL: 492 if reference else 804,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
        }
    )
    if not reference:
        counts[rerun.CLIP_CALL] = 1
    return counts


def fixture(stage):
    ref = stage / rerun.PHASE_PROBE_REFERENCE
    live = stage / "profiling/repeat-00000001/candidate/runs/compare-turbo-768-9700"
    folder = stage / "audit-9635"
    folder.mkdir()
    for rank in range(8):
        records = [
            dict(
                rank=rank,
                epoch=i // 200,
                batch_idx=i % 200,
                datapoint_index=8 * i + rank,
                tokens=768,
                valid_tokens=500,
                crop_sha256="c" * 64,
                pdb_id=["example"],
                preferred_chain_or_interface=["A"],
                height=1000 + 10 * i + rank,
            )
            for i in range(400)
        ]
        (folder / f"rank-{rank:05d}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    for run in (ref, live):
        run.mkdir(parents=True)
        write(run / "dispatch.json", calls(reference=run == ref))
        for rank in range(8):
            write(
                run / f"chunk-{rank:05d}.json",
                [
                    dict(
                        step=step,
                        rank=rank,
                        calls=32,
                        graphs=1,
                        threads=2,
                        backend="inductor",
                        smoke=False,
                        height=10 * step + rank + (0 if run == ref else 990),
                    )
                    for step in range(201, 401)
                ],
            )
    return ref, live


class SeedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.ref, cls.live = fixture(cls.stage)

    def test_two_independent_shapes(self):
        with (
            patch.object(
                evidence.suite, "receiver_evidence", side_effect=AssertionError
            ),
            patch.object(evidence.suite, "check_hybrid", side_effect=AssertionError),
        ):
            ref, old = evidence.receiver_evidence(plan(), self.ref, reference=True)
            current, heights = evidence.receiver_evidence(plan(), self.live)
        self.assertEqual(ref, calls(reference=True))
        self.assertEqual(evidence.project(ref), current)
        self.assertEqual(current | {rerun.CLIP_CALL: 1}, calls())
        self.assertNotIn(rerun.CLIP_CALL, current)
        self.assertEqual(old[0][0], 2010)
        self.assertEqual(
            heights,
            [[3000 + step * 10 + rank for step in range(200)] for rank in range(8)],
        )

    def test_guard_plan_and_roles(self):
        for field, value in (
            ("train_seed", 42),
            ("parent_job", True),
            ("parent_job", 0),
            ("nodes", True),
            ("per_node", 16),
            ("case", "receiver-pair"),
            ("receiver_loop", 1),
            ("audit384_job", 9635),
            ("audit_job", 8050),
            ("crop", 640),
            ("expected_calls", [rerun.PREP_CALL, rerun.CHUNK_CALL]),
            ("shared_readinto", True),
            ("compile_triangles", True),
            ("stack16", True),
            ("stack_norm_sha256", "bad"),
            ("chunk_dispatch_sha256", "bad"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.receiver_evidence(plan() | {field: value}, self.live)
        for run, ref in ((self.ref, False), (self.live, True), (self.live, 0)):
            with self.assertRaises(ValueError):
                evidence.receiver_evidence(plan(), run, reference=ref)

    def test_dispatch(self):
        for run in (self.ref, self.live):
            path = run / "dispatch.json"
            saved = path.read_text()
            values = json.loads(saved)
            try:
                for key, count in values.items():
                    for value in (count + 1, float(count), True):
                        with self.subTest(key=key, value=value):
                            write(path, values | {key: value})
                            with self.assertRaises(ValueError):
                                evidence.receiver_evidence(plan(), self.live)
                for extra in ("turbo_attention_fallback", "_cueq_triangle_mult"):
                    write(path, values | {extra: 0})
                    with self.assertRaises(ValueError):
                        evidence.receiver_evidence(plan(), self.live)
                path.write_text('{"turbo_attention": 600,' + saved[1:])
                with self.assertRaises(ValueError):
                    evidence.receiver_evidence(plan(), self.live)
            finally:
                path.write_text(saved)

    def test_missing_or_extra_evidence(self):
        for folder, pattern, out in (
            (self.live, "chunk-00004.json", "chunk-00008.json"),
            (self.live, "chunk-00004.json", "compiler-00000.json"),
            (self.stage / "audit-9635", "rank-00003.jsonl", "rank-00008.jsonl"),
        ):
            path, extra = folder / pattern, folder / out
            temp = path.rename(folder / "backup")
            try:
                with self.assertRaises(ValueError):
                    evidence.receiver_evidence(plan(), self.live)
                path.symlink_to(temp)
                with self.assertRaises(ValueError):
                    evidence.receiver_evidence(plan(), self.live)
            finally:
                temp.replace(path)
            extra.touch()
            try:
                with self.assertRaises(ValueError):
                    evidence.receiver_evidence(plan(), self.live)
            finally:
                extra.unlink()

    def test_shape_order_and_graphs(self):
        audit = self.stage / "audit-9635/rank-00007.jsonl"
        chunks = self.live / "chunk-00007.json"
        for path, before, after in (
            (audit, '"height": 1007', '"height": true'),
            (audit, '"tokens": 768', '"tokens": 384'),
            (audit, '"height": 1007', '"height": 1007, "height": 1007'),
            (audit, '"epoch": 1', '"epoch": 0'),
            (audit, '"height": 4997', '"height": 4996'),
            (chunks, '"height": 3007', '"height": 1007'),
            (chunks, '"height": 4997', '"height": 4996'),
            (chunks, '"rank": 7', '"rank": 6'),
            (chunks, '"step": 400', '"step": 399'),
            (chunks, '"graphs": 1', '"graphs": true'),
            (chunks, '"calls": 32', '"calls": 31'),
            (chunks, '"backend": "inductor"', '"backend": "eager"'),
            (chunks, '"threads": 2', '"threads": 1'),
            (chunks, '"smoke": false', '"smoke": true'),
        ):
            with (
                self.subTest(change=after),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                evidence.receiver_evidence(plan(), self.live)
        with (
            replaced(self.ref / chunks.name, '"calls": 32', '"calls": 31'),
            self.assertRaises(ValueError),
        ):
            evidence.receiver_evidence(plan(), self.ref, reference=True)
