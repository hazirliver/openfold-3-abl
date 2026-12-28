"""Guard one matched restart diagnostic. Never used for fresh training."""

import json
import os
import random
import re
import weakref
from functools import wraps
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_compare_entry as entry

PARENT = "node-cueq-384-8034"
# MSABlock replaces or removes the row attention constructed by its base
# class. The last block also removes its transition. Use stock initialization
# for those temporary weights, then require that they really were discarded.
TEMPORARY = {
    start + offset: ((8, 128) if offset == 0 else (64, 64), 1.0)
    for start in (83, 107, 131, 155)
    for offset in range(4)
} | {i: ((256, 64), 2.0) for i in (159, 160)}
FULL_COUNTS = (1485, 247032864)


def discarded_call(index, shape, scale, fan):
    if index not in TEMPORARY:
        return False
    require((shape, scale) == TEMPORARY[index] and fan == "fan_in")
    return True


def require(ok):
    if not ok:
        raise ValueError("Invalid guarded checkpoint restart")


def read(path):
    require(
        path.is_file()
        and path.resolve(strict=True) == path
        and 0 < path.stat().st_size <= 16384
    )
    return json.loads(path.read_bytes(), object_pairs_hook=entry._unique)


def random_digest(state):
    import numpy as np
    import torch

    return state.fingerprint(
        (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(torch.cuda.current_device()),
        )
    )["sha256"]


def validate(row, rank, trial):
    require(
        type(row) is dict
        and row.keys()
        == {
            "rank",
            "trial",
            "before",
            "after",
            "order",
            "constructor_ns",
            "calls",
            "numel",
            "restore",
        }
        and type(row["rank"]) is int
        and row["rank"] == rank
        and row["trial"] is trial
        and all(
            type(row[key]) is str and re.fullmatch(r"[a-f0-9]{64}", row[key])
            for key in ("before", "after", "order")
        )
        and all(
            type(row[k]) is int and row[k] > 0
            for k in ("constructor_ns", "calls", "numel")
        )
    )
    restored = row["restore"]
    require(
        type(restored) is dict
        and restored.keys()
        == {
            "version",
            "loads",
            "parameters",
            "aliases",
            "verified",
            "numel",
            "forwards",
        }
        and all(type(v) is int and v > 0 for v in restored.values())
        and restored["version"] == restored["loads"] == 1
        and restored["forwards"] == 5
        and restored["verified"] == restored["aliases"] >= restored["parameters"]
        and restored["parameters"] == row["calls"]
        and restored["numel"] == row["numel"]
    )
    return row


def compare(root, *, recheck=False):
    """Only return counts and times, after exact checks at both boundaries."""
    roles = entry.RECHECK_ROLES if recheck else entry.ROLES
    pairs = entry._records(root / "resume", lambda row, rank: row, roles)
    for role, rows in zip(roles, pairs, strict=True):
        for rank, row in enumerate(rows):
            validate(row, rank, role == "repeat")
    a, b, *last = pairs
    for left, *others in zip(*pairs, strict=True):
        require(
            all(
                left[k] == right[k]
                for right in others
                for k in left
                if k not in ("constructor_ns", "trial")
            )
        )
        require(left["restore"] == a[0]["restore"] and left["order"] == a[0]["order"])
    result = dict(
        control_ns=[r["constructor_ns"] for r in a],
        candidate_ns=[r["constructor_ns"] for r in b],
        matched_constructor_rng=entry.WORLD,
        per_rank=a[0]["restore"],
    )
    if recheck:
        result["recheck_ns"] = [r["constructor_ns"] for r in last[0]]
    return result


class Restart:
    """Require a prior verified stock arm and exact state before using new weights."""

    def __init__(self, root, role, rank):
        self.rank = rank
        self.trial = role == "repeat"
        self.counter = 0
        self.row = None
        self.path = root / "resume" / role / f"rank-{rank}.json"
        self.parent = (
            Path(os.environ["STAGE"]) / "runs" / PARENT / "checkpoints/last.ckpt"
        ).resolve(strict=True)
        require(
            (
                role in entry.ROLES
                or (
                    role == "recheck"
                    and (root / "selection").read_text().strip() == "restart-recheck"
                )
            )
            and rank in range(entry.WORLD)
            and self.parent.is_file()
            and self.parent.parent.name == "checkpoints"
            and self.parent.parent.parent.name == PARENT
            and self.path.parent.is_dir()
            and self.path.parent.resolve() == self.path.parent
            and not os.path.lexists(self.path)
        )
        if self.trial:
            self.stock = validate(
                read(root / "resume/control" / self.path.name), rank, False
            )
            self.reference = entry.validate(
                read(root / "entry/control" / self.path.name), rank
            )

    def install(self, stack, state):
        from scripts.openbind.profiling import (
            rank_clock_init,
            rank_clock_restore,
            rank_clock_uniform,
        )

        descriptor, initialization = rank_clock_init._targets()
        constructor = descriptor.func
        original = initialization.trunc_normal_init_
        owner = get_ident()
        changed, shapes, temporary = [], [], {}
        rank_clock_uniform.check_sampler(initialization)

        @wraps(original)
        def initialize(weights, scale=1.0, fan="fan_in"):
            require(get_ident() == owner)
            shapes.append((tuple(weights.shape), scale, fan))
            if discarded_call(len(shapes), *shapes[-1]):
                temporary[len(shapes)] = weakref.ref(weights)
                return original(weights, scale, fan)
            changed.append(weakref.ref(weights))
            if self.trial:
                return rank_clock_uniform.advance(initialization, weights, scale, fan)
            return original(weights, scale, fan)

        @wraps(constructor)
        def build(runner):
            settings = runner.ckpt_load_settings
            require(
                self.row is None
                and get_ident() == owner
                and not runner.preemption_safe_resume
                and settings.manual_checkpoint_loading is False
                and settings.strict_loading is True
                and not settings.init_from_ema_weights
                and not runner.do_manual_ckpt_loading
                and runner.ckpt_path
                and Path(runner.ckpt_path).resolve(strict=True) == self.parent
            )
            before = random_digest(state)
            if self.trial:
                require(before == self.stock["before"])
            with patch.object(initialization, "trunc_normal_init_", initialize):
                start = perf_counter_ns()
                module = constructor(runner)
                elapsed = perf_counter_ns() - start
            total = sum(s[0][0] * s[0][1] for s in shapes)
            require(
                (len(shapes), total) == FULL_COUNTS
                and temporary.keys() == TEMPORARY.keys()
                and all(ref() is None for ref in temporary.values())
            )
            self.row = dict(
                rank=self.rank,
                trial=self.trial,
                before=before,
                after=random_digest(state),
                order=state.fingerprint(shapes)["sha256"],
                constructor_ns=elapsed,
                calls=len(changed),
                numel=total - sum(a * b for (a, b), _ in TEMPORARY.values()),
            )
            if self.trial:
                require(
                    all(
                        self.row[k] == self.stock[k]
                        for k in ("after", "order", "calls", "numel")
                    )
                )
            self.check = stack.enter_context(rank_clock_restore.guard(module, changed))
            return module

        stack.enter_context(patch.object(descriptor, "func", build))

    def before_forward(self, state, draw):
        require(
            self.row is not None
            and self.counter < 5
            and draw["step"] == self.counter + 6
        )
        if self.trial:
            require(self.reference["state"] == state)
            require(self.reference["draws"][self.counter] == draw)
        self.counter += 1

    def publish(self):
        require(self.counter == 5 and self.row is not None)
        row = validate(
            dict(self.row, restore=self.check.result()), self.rank, self.trial
        )
        if self.trial:
            require(row["restore"] == self.stock["restore"])
        with self.path.open("x") as stream:
            json.dump(row, stream, allow_nan=False)
