"""Ensure decoder selection stays fixed when changing handoff at depth 12."""

import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import zip_receive_rank


class RoleTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.keys = ["clean-1", "clean-2"]
        self.plan = {"jobs": [["candidate", k, "off"] for k in self.keys]}
        self.campaign = self.root / "candidate"
        self.attempt = self.campaign / "attempt"
        self.attempt.mkdir(parents=True)

    def env(self, key):
        return dict(
            PAIR_ROOT=str(self.root),
            ATTEMPT=str(self.attempt),
            C=str(self.campaign),
            RUN_KEY=key,
            MODE="off",
            STOP="400",
            OF3_SHARED_GRAPH_LOOP="1",
            OF3_TRIANGLE_BACKEND="cueq",
            OF3_OBSERVE=str(self.root / "observations" / f"candidate-{key}"),
        )

    def test_only_native_decoder(self):
        for key, mode in zip(self.keys, ("sync", "receive"), strict=True):
            env = self.env(key)
            self.assertEqual(zip_receive_rank.role(env, self.plan), "candidate-" + mode)
            for change in (
                dict(C=str(self.root / "baseline")),
                dict(RUN_KEY="clean-3"),
                dict(MODE="markers"),
                dict(STOP="244"),
                dict(OF3_SHARED_GRAPH_LOOP="0"),
                dict(OF3_TRIANGLE_BACKEND="turbo"),
                dict(OF3_OBSERVE=str(self.root / "observations" / f"baseline-{key}")),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    zip_receive_rank.role({**env, **change}, self.plan)

    def test_order_and_directory(self):
        with self.assertRaises(ValueError):
            zip_receive_rank.role(
                self.env("clean-1"), {"jobs": self.plan["jobs"][::-1]}
            )
        link = self.campaign / "link"
        link.symlink_to(self.attempt)
        with self.assertRaises(ValueError):
            zip_receive_rank.role(
                {**self.env("clean-2"), "ATTEMPT": str(link)}, self.plan
            )
