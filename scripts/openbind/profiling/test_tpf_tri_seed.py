"""Synthetic seed-43 checks. No timing from this fixture is evidence."""

import unittest

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, tpf_tri_quality
from scripts.openbind.profiling import tpf_tri_seed as probe

SPEC = card.SEED_TRI


def fixture():
    record = card.read(card.ROOT / "tpf-tri-768-pair.json")
    record.update(
        train_seed=43,
        parent_job=9662,
        audit_job=9635,
        audit384_job=9634,
        dispatch_reference=9310,
        reference_job=9729,
    )
    for name, job in zip(SPEC.roles, SPEC.jobs, strict=True):
        arm = record[name]
        arm.update(
            job=job,
            timed_valid_tokens=820614,
            valid_tokens_per_second=820614 / arm["timed_seconds"],
        )
        arm["coverage"].update(tpf_tri_quality.dispatch_counts(200, 317, name))
    return record


class TriSeed(unittest.TestCase):
    def test_reconcile(self):
        data = fixture()
        self.assertEqual(probe.validate(data, 9729, 9730), data)
        self.assertEqual(data["tiles"]["coverage"]["joint_forward"], 596544)
        a, b = card.timing(SPEC, 768, data)
        self.assertEqual((a.tokens, b.tokens), (820614, 820614))
        old = card.read(card.ROOT / "tpf-tri-768-pair-blocks.json")
        old.update(jobs=[9729, 9730], train_seed=43, parent_job=9662)
        paired_blocks.verify(old, data)
        with self.assertRaises(ValueError):
            paired_blocks.verify(old | dict(parent_job=8051), data)

    def test_bad_aggregate(self):
        for path, field, value in (
            ((), "train_seed", 42),
            ((), "audit_job", 9634),
            ((), "parent_job", 8051),
            ((), "dispatch_reference", 9729),
            ((), "reference_job", 9310),
            ((), "receiver_loop", 1),
            (("original",), "first_clip_calls", 1),
            (("tiles",), "timed_valid_tokens", 810930),
            (("tiles", "coverage"), "joint_forward", 571584),
            (("tiles", "coverage"), "backward", 166399),
            (("tiles", "coverage"), "recycles", 2536.0),
            (("original", "coverage"), "joint_forward", 596544),
            (("comparison",), "throughput_pct", 1.0),
            (("comparison",), "matched_rank_heights", 1599),
            (("original", "receiver", "warmup"), "deliveries", 159),
        ):
            data = fixture()
            target = data
            for k in path:
                target = target[k]
            target[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                card.timing(SPEC, 768, data)

    def test_launch_arguments(self):
        for worker, mode in (("worker-11", "dry"), ("worker-0", "other")):
            with self.assertRaises(ValueError):
                probe.run(worker, mode)
        for digest in ("no", probe.DIGEST + " "):
            with self.assertRaises(ValueError):
                probe.launcher(probe.PARENT, digest, probe.SNAPSHOT)
