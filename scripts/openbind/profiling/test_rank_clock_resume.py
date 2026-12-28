"""Exercise a guarded restart on an aliased CPU module."""

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_resume as resume


def example(rank, trial):
    return dict(
        rank=rank,
        trial=trial,
        before=f"{rank:064x}",
        after=f"{rank + 8:064x}",
        order="c" * 64,
        constructor_ns=50 if trial else 100,
        calls=1,
        numel=12,
        restore=dict(
            version=1,
            loads=1,
            parameters=1,
            aliases=2,
            verified=2,
            numel=12,
            forwards=5,
        ),
    )


class ProofTest(unittest.TestCase):
    def test_temporary_layout(self):
        self.assertEqual(len(resume.TEMPORARY), 18)
        self.assertEqual(sum(a * b for (a, b), _ in resume.TEMPORARY.values()), 86016)
        self.assertFalse(resume.discarded_call(161, (256, 64), 2.0, "fan_in"))
        for i, (shape, scale) in resume.TEMPORARY.items():
            self.assertTrue(resume.discarded_call(i, shape, scale, "fan_in"))
            with self.assertRaises(ValueError):
                resume.discarded_call(i, (10, 10), scale, "fan_in")

    def test_guards(self):
        for bad in (
            {"trial": 0},
            {"rank": False},
            {"calls": 2},
            {"numel": 13},
            {"constructor_ns": -1},
            {"before": "0"},
            {"order": "G" * 64},
            {"secret": "extra"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resume.validate(example(0, False) | bad, 0, False)
        for k, v in (
            ("version", 2),
            ("loads", True),
            ("forwards", 4),
            ("aliases", 1),
            ("verified", 1),
            ("parameters", 2),
        ):
            row = example(0, False)
            row["restore"][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                resume.validate(row, 0, False)


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "numpy", "scipy")), "optional CPU runtime"
)
class RestartTest(unittest.TestCase):
    def setUp(self):
        from openfold3.core.model.primitives import initialization as init
        from scripts.openbind.profiling import rank_clock_init, rank_clock_state

        torch = init.torch
        self.enterContext(patch.object(resume, "TEMPORARY", {}))
        self.enterContext(patch.object(resume, "FULL_COUNTS", (1, 12)))
        self.addCleanup(init.np.random.set_state, init.np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for path in ("entry/control", "resume/control", "resume/repeat"):
            (self.root / path).mkdir(parents=True)
        self.enterContext(patch.dict(os.environ, STAGE=str(self.root)))
        self.parent = self.root / "runs" / resume.PARENT / "checkpoints" / "last.ckpt"
        self.parent.parent.mkdir(parents=True)
        self.parent.touch()
        self.enterContext(
            patch.object(
                torch.cuda,
                "get_rng_state",
                return_value=torch.zeros(8, dtype=torch.uint8),
            )
        )
        self.enterContext(patch.object(torch.cuda, "current_device", return_value=0))
        self.state = rank_clock_state
        self.init = init
        self.torch = torch
        self.settings = SimpleNamespace(
            manual_checkpoint_loading=False,
            strict_loading=True,
            init_from_ema_weights=False,
        )

        class Runner:
            preemption_safe_resume = False
            do_manual_ckpt_loading = False
            ckpt_load_settings = self.settings
            ckpt_path = self.parent

            @cached_property
            def lightning_module(runner):
                m = torch.nn.Module()
                m.model = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False))
                m.model[0].register_parameter("tied", m.model[0].weight)
                init.trunc_normal_init_(m.model[0].weight)
                return m

        self.Runner = Runner
        self.enterContext(
            patch.object(
                rank_clock_init,
                "_targets",
                return_value=(Runner.lightning_module, init),
            )
        )
        fp = rank_clock_state.fingerprint(torch.zeros(1))
        self.snapshot = dict.fromkeys(resume.entry.STATE, fp)
        self.draws = [
            dict(step=s, **dict.fromkeys(resume.entry.DRAW, fp))
            for s in resume.entry.STEPS
        ]
        (self.root / "entry/control/rank-0.json").write_text(
            json.dumps(dict(rank=0, state=self.snapshot, draws=self.draws))
        )

    def run_arm(self, role="control", seed=34, bad=None):
        trial = role == "repeat"
        proof = resume.Restart(self.root, role, 0)
        self.init.np.random.seed(seed)
        self.torch.random.default_generator.manual_seed(43)
        original = self.init.trunc_normal_init_
        with ExitStack() as stack:
            proof.install(stack, self.state)
            m = self.Runner().lightning_module
            self.assertIs(self.init.trunc_normal_init_, original)
            self.assertEqual(
                m.model[0].weight.count_nonzero().item(), 0 if trial else 12
            )
            reference = {k: self.torch.ones_like(v) for k, v in m.state_dict().items()}
            m.load_state_dict(reference, strict=True)
            for i, draw in enumerate(self.draws):
                proof.before_forward(
                    {} if bad == "state" else self.snapshot,
                    dict(draw, rng={}) if i == 3 and bad == "draw" else draw,
                )
                self.assertEqual(m.model(self.torch.ones(4)).tolist(), [4.0] * 3)
        proof.publish()
        return resume.read(proof.path)

    def test_pair(self):
        for role in resume.entry.ROLES:
            r = self.run_arm(role)
            self.assertEqual(r["restore"], example(0, False)["restore"])
            for rank in range(1, 8):
                (self.root / f"resume/{role}/rank-{rank}.json").write_text(
                    json.dumps(dict(r, rank=rank))
                )
        self.assertEqual(resume.compare(self.root)["matched_constructor_rng"], 8)
        p = self.root / "resume/repeat/rank-2.json"
        p.write_text(json.dumps(dict(resume.read(p), after="0" * 64)))
        with self.assertRaises(ValueError):
            resume.compare(self.root)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            self.run_arm("repeat")
        self.run_arm()
        for bad in ({"seed": 0}, {"bad": "state"}, {"bad": "draw"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_arm("repeat", **bad)
            self.assertFalse((self.root / "resume/repeat/rank-0.json").exists())

    def test_recheck_uses_fresh_stock_constructor(self):
        (self.root / "resume/recheck").mkdir()
        selector = self.root / "selection"
        selector.write_text("restart")
        with self.assertRaises(ValueError):
            self.run_arm("recheck")
        selector.write_text("restart-recheck")
        first = self.run_arm("control")
        self.assertTrue(self.run_arm("repeat")["trial"])
        final = self.run_arm("recheck")
        self.assertFalse(final["trial"])
        self.assertEqual(dict(final, constructor_ns=first["constructor_ns"]), first)
        with self.assertRaises(ValueError):
            self.run_arm("recheck")

    def test_wrong_resume(self):
        for field, value in (
            ("ckpt_path", None),
            ("preemption_safe_resume", True),
            ("do_manual_ckpt_loading", True),
        ):
            with (
                self.subTest(field=field),
                patch.object(self.Runner, field, value),
                self.assertRaises(ValueError),
            ):
                self.run_arm()
        for k, v in (
            ("strict_loading", False),
            ("init_from_ema_weights", True),
            ("manual_checkpoint_loading", True),
        ):
            with (
                self.subTest(k=k),
                patch.object(self.settings, k, v),
                self.assertRaises(ValueError),
            ):
                self.run_arm()
