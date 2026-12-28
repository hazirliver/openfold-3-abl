"""Rehearse the sampler timing path on the 10007 clock. No clean rate here."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_clock as base
from scripts.openbind.profiling import index_phase_windows as windows
from scripts.openbind.profiling import index_sampler_entry as entry
from scripts.openbind.profiling import rerun, sampler_counts, sampler_smoke
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

TRACE = "06ffa70387bf2b857f9536afe50bb87305e0ddb1974631c674c84be93895a81e"
PREFIX = "a916a6655c08ee750172af959245c7917eb0b9a082f9e053c5631818f5dc4fb9"
RUNNER = "af873e5f81511cb5c99d195c5887632a546b3e2c703b6c1c5811675a9f5ada90"
FAST = "57f88adb5c5fbea834fcaed53092894c77a5b8ee67ca523bd8f8199f67a4fbd2"
COUNTS = "72b8bb22a222cc83a470db98a077048e68926415d76abd8eec6f7b73281790bd"
HELPERS = "51d2f9d0a0b6918969aee4a55469d419e811ba3fb4ee77c19b2806cd264a3078"
# Bind verified coverage from two independent exports of the five-step replay.
PROOF = "1c88c7efe4415814e5ab7a22678bba0fbd90c6f6d0dfa5d6005824c8628dff84"
RESULT = "580c659474e6ceb4116ecff54e5f5ad9808fec33f34b45d16c2c806e9f0afd0a"
command = base.command


def evidence():
    base.training.evidence()
    require(PROOF and windows.reference(10007)["job"] == 10007)
    data = base.budget.card.read(windows.ROOT / "sampler-768-smoke.json")
    require(base.budget.digest(data) == PROOF)
    coverage = sampler_smoke.coverage(data, data["job"])
    require(coverage["complete_coverage"])
    return coverage


def stage(root):
    folder = base.stage(root)
    sources = {k: v for k, v in sampler_smoke.PINS.items() if k != "sampler_probe"}
    sources.update(sampler_fast=FAST, sampler_counts=COUNTS)
    for name, pin in sources.items():
        src = rerun.HERE / (name + ".py")
        dest = folder / src.name
        require(
            src.resolve(strict=True) == src
            and rerun.sha(src) == pin
            and not dest.exists()
            and not dest.is_symlink()
        )
        shutil.copyfile(src, dest)
        require(rerun.sha(dest) == pin)
    anchor = '            helpers.append(HERE / "adds_fast.py")'
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (
                anchor,
                anchor
                + f"""
            for sampler_name, sampler_pin in {sources!r}.items():
                sampler = HERE / (sampler_name + ".py")
                if sha(sampler) != sampler_pin:
                    raise ValueError("Unexpected sampler timing source")
                helpers.append(sampler)""",
                1,
            )
        ],
    )
    start = "            self.fused_counts = []"
    end = "        state.fusion.close()"
    cleanup = '            if hasattr(self, "fusion"):'
    tick = "            if step != 201 + len(self.fused_counts) or step > 244:"
    replace(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                start,
                start
                + """
            from contextlib import ExitStack
            from scripts.openbind.profiling import sampler_fast

            self.sampler_stack = ExitStack()
            self.sampler = self.sampler_stack.enter_context(
                sampler_fast.Candidate(
                    pl_module.model, trainer.datamodule, reuse=True
                ).install()
            )""",
                1,
            ),
            (
                tick,
                """            if len(self.sampler.rows) != step - 200:
                raise ValueError("Missing or duplicate sampler call")
"""
                + tick,
                1,
            ),
            (
                end,
                """        from scripts.openbind.profiling import sampler_counts
        state.sampler_stack.close()
        sampler_counts.commit(state.sampler, rank, out)
"""
                + end,
                1,
            ),
            (
                cleanup,
                """            if hasattr(self, "sampler_stack"):
                self.sampler_stack.close()
"""
                + cleanup,
                1,
            ),
        ],
    )
    hook = "    suite._fused_receipts(attempt)"
    replace(
        folder / "prefix.py",
        PREFIX,
        [
            (
                hook,
                hook
                + """
    from scripts.openbind.profiling import sampler_counts
    sampler_counts.read(attempt)""",
                1,
            ),
        ],
    )
    return folder


def rehearsal(folder, node):
    with patch.object(base, "HELPERS", HELPERS):
        return base.rehearsal(folder, node)


def emit(job):
    require(type(job) is int and (job == 100 or 10013 < job < 10**9))
    with patch.object(base, "HELPERS", HELPERS), patch.dict(windows.JOBS, {job: None}):
        code = entry.emit(job)
    call = "    return dict(**data, coverage=suite._batch_receipts(attempt)"
    require(code.count(call) == 1)
    code = code.replace(
        call,
        "    from scripts.openbind.profiling import sampler_counts\n"
        "    sampler = sampler_counts.read(attempt)\n"
        + call.replace("**data,", "**data, sampler=sampler,"),
    )
    compile(code, "sampler_clock", "exec")
    return code


def validate(data, job, *, fixture=False, candidate=False):
    require(
        type(job) is int
        and (job == 100 if fixture else 10013 < job < 10**9)
        and type(data) is dict
        and {"sampler", "windows", "entry"} <= data.keys()
    )
    check = {k: v for k, v in data.items() if k not in ("sampler", "windows", "entry")}
    # The historical digest covers 10007. A different complete receipt is
    # pinned below, including the additional ledgers and per-rank matrices.
    with patch.object(base, "RESULT", ""):
        base.validate(check, job, fixture=fixture, candidate=True)
    windows.reconcile(data["windows"], check)
    entry.reconcile(data["entry"], data["windows"]["intervals_ns"]["sample_diffusion"])
    sampler_counts.validate(data["sampler"])
    if not fixture:
        require(
            base.budget.digest(data) == RESULT or (candidate is True and RESULT == "")
        )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    for name in ("check", "submit"):
        action.add_argument("--" + name, action="store_true")
    for name in ("emit", "candidate-digest", "validate"):
        action.add_argument("--" + name, type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit is not None:
        require(args.node is None)
        print(emit(args.emit))
        return
    if args.validate is not None or args.candidate_digest is not None:
        require(args.node is None)
        data = json.load(sys.stdin, object_pairs_hook=unique)
        if args.validate is not None:
            print(json.dumps(validate(data, args.validate), indent=2, allow_nan=False))
        else:
            validate(data, args.candidate_digest, candidate=True)
            print(base.budget.digest(data))
        return
    if not args.node:
        cli.error("Expected one worker")
    if args.check or args.submit:
        evidence()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "clock")
        dry = rehearsal(folder, args.node)
        if args.check or args.submit:
            subprocess.run(
                [*command(folder, args.node), "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
