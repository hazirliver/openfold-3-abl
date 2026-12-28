"""Check two-node scalar distances and rejection of unmatched evidence."""

import unittest
from itertools import combinations
from unittest.mock import patch

from scripts.openbind.profiling import index16_variation as variation
from scripts.openbind.profiling.test_index16_pair_clip import synthetic


def sample(data):
    _, batches, means, _, _ = data
    items = [x for batch in batches.values() for x in batch]
    return (
        [x["grad_norm"] for x in items],
        [x["components"]["loss"] for x in items],
        list(means.values()),
    )


class Variation(unittest.TestCase):
    def setUp(self):
        timing, runs = synthetic()
        clip = variation.clip
        self.a, self.b = map(sample, runs)
        samples = {9552: self.a, 9627: self.b, 9888: self.a, 9889: self.b}
        self.rows = [
            dict(left=a, right=b, **variation.differences(samples[a], samples[b]))
            for a, b in combinations(samples, 2)
        ]
        for role, data in zip(clip.ROLES, runs, strict=True):
            timing[role]["mean_loss"] = variation.fmean(data[2].values())
        controls = [
            ("", dict(timing[k], job=job))
            for k, job in zip(clip.ROLES, (9552, 9627), strict=True)
        ]
        self.enterContext(patch.object(clip, "_controls", return_value=controls))
        self.enterContext(patch.object(clip, "timing", return_value=timing))
        self.enterContext(
            patch.object(
                variation.card, "read", return_value=clip._summarize(timing, runs)
            )
        )

    def test_rank_and_warmup(self):
        rows = variation.validate(self.rows)
        self.assertEqual(rows[-1]["first_loss"], 400)
        self.assertEqual(rows[-1]["first_norm"], 201)
        self.assertEqual(rows[-1]["clip_disagreements"], 2)
        self.assertEqual(rows[-1]["capped_mae"], 8 / 3200)
        self.assertIsNone(rows[1]["first_loss"])
        self.assertEqual(rows[1]["norm_mae"], 0)
        self.assertIn("9888 → 9889 | 201 | 400 | 2", variation.report(rows))
        with self.assertRaises(ValueError):
            variation.differences(self.a, (self.b[0][:-1], *self.b[1:]))

    def test_reject_alterations(self):
        for key, value in (
            ("left", 9627),
            ("right", True),
            ("first_loss", 401),
            ("first_norm", None),
            ("clip_disagreements", 3),
            ("norm_mae", float("nan")),
            ("capped_mae", 1.0),
            ("loss_mae", -1.0),
            ("update_mae", 0.0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                variation.validate([dict(self.rows[0], **{key: value}), *self.rows[1:]])
        with self.assertRaises(ValueError):
            variation.validate(self.rows[1:])
        with self.assertRaises(ValueError):
            variation.validate([*self.rows[:-1], dict(self.rows[-1], norm_mae=1.0)])


class Archive(unittest.TestCase):
    def test_archived_readers(self):
        source = variation.emit(history=True)
        compile(source, "variation", "exec")
        self.assertIn("stack16_delivery", source)
        self.assertIn("stack16_optimizer", source)
        self.assertNotIn("index16_pair", source)

    @unittest.skipUnless(variation.PIN, "Requires the complete two-host measurements")
    def test_archive(self):
        name = variation.power.STEM + "-variation.json"
        rows = variation.card.read(variation.card.ROOT / name)
        self.assertEqual(variation.digest(variation.validate(rows)), variation.PIN)
        self.assertEqual(
            variation.digest(rows[:1]),
            "75c51e8de7d06686dfe57963fb5b9d1e02fb3878792cd3bc960a6e6d256ee83a",
        )
        compile(variation.emit(), "variation", "exec")
