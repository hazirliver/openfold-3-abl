"""Observe the actual 60-slot replay substitution across the memory window.

Use a fresh 44-update phase prefix. Only the timing arm skips the native replay.
No check kernels or host snapshots. Require the prior 60-slot operand, gradient
and memory diagnostics before running a real job.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import phase_followup, rerun, tpf_slot60
from scripts.openbind.profiling import tpf_slot_cost as cost
from scripts.openbind.profiling import tpf_slot_restore as restore
from scripts.openbind.profiling.hopper_checks import require, unique

TIMING = "98077c40044b1c48e3cd46abc7f947a6fd05ce1212c4f1219725d673e59e2742"
MODULE = "tpf_slot_timing.py"
TRIAL = "tpf-slot-60-restore.json"
START = """            if hasattr(self, "kernel_trial"):
                self.kernel_tracker = self.kernel_trial.install("""
BIND = """            if slot_window:
                if step == 201:
                    self.kernel_tracker = self.kernel_trial.install(pl_module.model)
                self.kernel_tracker.start_step(step)
                self.collective_tracker = slot_collectives.install(
                    pl_module.grad_manager, trainer.strategy, pl_module.device
                )
            elif hasattr(self, "kernel_trial"):
                self.kernel_tracker = self.kernel_trial.install("""
CLOSE = """                probe = self.kernel_tracker.close()
                del self.kernel_tracker"""
END = """                if slot_window:
                    probe = self.kernel_tracker.finish_step(step)
                    if step == 244:
                        self.kernel_tracker.remove()
                        del self.kernel_tracker
                else:
                    probe = self.kernel_tracker.close()
                    del self.kernel_tracker"""


def stage(root):
    folder = tpf_slot60.stage(root)
    src = rerun.HERE / MODULE
    require(src.resolve(strict=True) == src and rerun.sha(src) == TIMING)
    require(not (folder / MODULE).exists())
    shutil.copy(src, folder / MODULE)
    key = "slot_window_sha256=SLOT_OBSERVER,"
    guard = 'rerun.sha(Path(window_observer.__file__)) != plan["slot_window_sha256"]'
    verify = 'rerun.sha(Path(tpf_slot_observer.__file__)) == plan["slot_window_sha256"]'
    pin = 'rerun.sha(Path(tpf_slot_timing.__file__)) == plan["slot_timing_sha256"]'
    tpf_slot60.rewrite(
        folder / "rerun.py",
        restore.BASE,
        [
            (key, key + f" slot_timing_sha256={TIMING!r},", 2),
            (
                "helpers.extend((observer, collective))",
                f"helpers.extend((observer, collective, HERE / {MODULE!r}))",
                1,
            ),
        ],
    )
    tpf_slot60.rewrite(
        folder / "trace_rank.py",
        restore.TRACE,
        [
            ("self.kernel_trial = window_observer", "self.kernel_trial = timing", 1),
            (
                "from scripts.openbind.profiling import rerun, slot_collectives",
                "from scripts.openbind.profiling import rerun, slot_collectives\n"
                "        from scripts.openbind.profiling import "
                "tpf_slot_timing as timing",
                1,
            ),
            (
                guard,
                'rerun.sha(Path(timing.__file__)) != plan["slot_timing_sha256"]\n'
                f"            or {guard}",
                1,
            ),
            (START, BIND, 1),
            (CLOSE, END, 1),
        ],
    )
    tpf_slot60.rewrite(
        folder / "suite.py",
        restore.SUITE,
        [
            (
                "import rerun, slot_collectives, tpf_slot_observer",
                "import rerun, slot_collectives, tpf_slot_observer, tpf_slot_timing",
                1,
            ),
            (verify, f"{pin}\n        and {verify}", 1),
            (
                'check = tpf_slot_observer.validate(row["proof"])',
                'check = tpf_slot_timing.validate(row["proof"])',
                1,
            ),
            (
                'verified_slots=sum(c["verified_outputs"]',
                'restored=sum(c["restored"]',
                1,
            ),
            (
                'rng_checks=sum(c["rng_checks"] for c in checks)',
                'copies=sum(c["copy_count"] for c in checks)',
                1,
            ),
            ('input_checks=sum(c["input_content_checks"]', 'native=sum(c["native"]', 1),
        ],
    )
    return folder


def prior(root=cost.ROOT):
    cost.deep(cost.read(root, cost.DEEP_WINDOW), cost.read(root, cost.DEEP_INPUTS))
    path = root / TRIAL
    require(path.is_file() and not path.is_symlink())
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(data["job"] == 9668)
    with tempfile.TemporaryDirectory() as tmp:
        folder = restore.stage(Path(tmp) / "proof")
        rebuilt = restore.collect(folder, data["per_rank_update"], 9668)
        require(rebuilt == data)


def pins(folder):
    return {
        p: rerun.sha(folder / p)
        for p in (
            "rerun.py",
            "trace_rank.py",
            "suite.py",
            "slot_collectives.py",
            "tpf_slot_observer.py",
            MODULE,
        )
    }


READER = """
import sys
from scripts.openbind.profiling import rerun
try:
    root = Path.cwd()
    folder = Path(rerun.__file__).resolve().parent
    require(folder == root / "candidate/src/scripts/openbind/profiling", "Source")
    require(all(rerun.sha(folder / k) == v for k,v in pins.items()), "Pins")
    data = extract(root, int(sys.argv[1]))
    print(json.dumps(dict(sources=pins,proof=data),allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit("Invalid timing window at %s %d" % (name,tb.tb_lineno))
"""


def emit(folder):
    text, guard, _ = (
        (rerun.HERE / "phase_energy.py")
        .read_text()
        .partition('if __name__ == "__main__":')
    )
    require(guard)
    return text + f"\npins={pins(folder)!r}\n" + READER


def validate(folder, data, job):
    return validate_sources(pins(folder), data, job)


def validate_sources(expected_pins, data, job):
    require(type(job) is int and job > 9670 and set(data) == {"sources", "proof"})
    require(data["sources"] == expected_pins)
    x = data["proof"]
    require(
        x["core_sha256"] == rerun.PHASE_CORE
        and phase_followup.numeric({k: v for k, v in x.items() if k != "core_sha256"})
    )
    require(
        (
            x["job"],
            x["reference_job"],
            x["verified_draws"],
            x["compiled_calls"],
            x["first"],
            x["last"],
            x["rank_updates"],
            x["limit_w"],
            x["per_node"],
        )
        == (job, 9310, 352, 11264, 221, 244, 192, 700, 8)
    )
    rows = x["slot_memory"]
    require(len(rows) == 8)
    for rank, r in enumerate(rows):
        expected = dict(
            rank=rank,
            updates=44,
            retained_bytes=60 * 297 * 2**20,
            restored=44 * 60,
            copies=44 * 60 * 3,
            native=110 * 60,
            reductions=132,
            attention_samples=3 * 44,
            reduction_samples=264,
            retries=0,
            ooms=0,
        )
        memory = {
            "min_flat_free_bytes",
            "min_reduction_free_bytes",
            "min_free_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        }
        require(
            type(r) is dict
            and r.keys() == expected.keys() | memory
            and all(type(v) is int for v in r.values())
            and all(r[k] == v for k, v in expected.items())
        )
        require(
            81 * 2**30
            >= r["min_flat_free_bytes"]
            >= r["min_reduction_free_bytes"]
            >= 8 * 2**30
            and 81 * 2**30 >= r["min_free_bytes"] >= 8 * 2**30
            and r["retained_bytes"]
            <= r["peak_allocated_bytes"]
            <= r["peak_reserved_bytes"]
            <= 73 * 2**30
        )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    group.add_argument("--emit", action="store_true")
    group.add_argument("--validate", type=int)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "trial")
        if args.emit or args.validate is not None:
            if args.node:
                cli.error("No worker expected offline")
            if args.emit:
                print(emit(folder))
            else:
                data = json.load(sys.stdin, object_pairs_hook=unique)
                print(
                    json.dumps(
                        validate(folder, data, args.validate), allow_nan=False, indent=2
                    )
                )
            return
        if not re.fullmatch("worker-([0-9]|10)", args.node or ""):
            cli.error("Expected worker-N")
        cmd = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            *tpf_slot60.PROBES["window"],
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            args.node,
        ]
        if args.submit or args.check:
            prior()
            cmd.append("--check" if args.check else "--submit")
        subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    main()
