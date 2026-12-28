"""Replay five shadow updates with a serial or concurrent 10010 build.

Run locally first with MODE worker-N. Add --check or --submit to use an
authorized pilot. Pipe MODE --emit to PYTHONPATH=candidate/src python3 -BS -
JOB in its private campaign and read the result here with MODE --collect JOB.
"""

import argparse
import ast
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_concurrent_build as build
from scripts.openbind.profiling import tpf_concurrent_gate as gate
from scripts.openbind.profiling import tpf_dual_prefix as prior
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

BASE = "9d9f04951a030690c954cc944ea6958b2f011060fef07b529ae9d83dd882548f"
TRACE = "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027"
LAUNCH = "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517"
BUNDLE = "d8645a19e54997aac73833fb2f58c1d050f806cb5100e8b709fb8a6621a12e93"
HELPERS = dict(
    serial="623c1e103540a72a110bfd8412a738548a1063fc68c1c432d95bedfb2965e778",
    concurrent="1c5a3b273d9c89bab206cfe922e011207a031df636ed5b5f28266a3d387786cd",
)
GATE = "tpf_concurrent_gate.py"
EPOCH = """
        def on_train_epoch_start(self, trainer, pl_module):
            from scripts.openbind.profiling import tpf_concurrent_gate as startup

            if self.kernel_name != "joint" or hasattr(self, "startup"):
                raise ValueError("Expected one dual shadow epoch")
            self.startup = startup.wait(trainer, rank, rank_entry, rank_cpus)
            super().on_train_epoch_start(trainer, pl_module)

"""
SAVE = """                    with (out / "startup.json").open("x") as stream:
                        json.dump(self.startup, stream, allow_nan=False)
"""


def _manifest(folder):
    names = [*build.stage(folder), GATE]
    src, dst = rerun.HERE / GATE, folder / GATE
    require(
        src.resolve(strict=True) == src and not dst.exists() and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    path = folder / "rerun.py"
    old = path.read_text()
    header = old[old.index("TPF_JOINT_FILES = ") : old.index("TPF_JOINT_BUNDLE = ")]
    original = ast.literal_eval(header.split(" = ", 1)[1])
    names = original + names
    require(len(names) == len(set(names)))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in names)
    bundle = hashlib.sha256(index.encode()).hexdigest()
    replace(
        path,
        BASE,
        [
            (header, f"TPF_JOINT_FILES = {names!r}\n", 1),
            (prior.BUNDLE, bundle, 1),
        ],
    )
    return bundle


def _rank(folder):
    begin = "                self.kernel_tracker = self.kernel_trial.install("
    end = "                if slot_window:\n                    self.collective_tracker"
    save = '                    with (out / f"{self.kernel_name}-checks.json")'
    replace(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                "\nimport torch\n",
                '\nif __name__ == "__main__":\n    rank_entry = monotonic_ns()\n'
                "    rank_cpus = os.sched_getaffinity(0)\n\nimport torch\n",
                1,
            ),
            (
                "    class Trace(metrics.UpdateMetrics):\n",
                "    class Trace(metrics.UpdateMetrics):\n" + EPOCH,
                1,
            ),
            (
                begin,
                "                if step == 201:\n"
                '                    self.startup["install"] = monotonic_ns()\n'
                + begin,
                1,
            ),
            (
                end,
                "                if step == 201:\n"
                '                    self.startup["installed"] = monotonic_ns()\n'
                + end,
                1,
            ),
            (save, SAVE + save, 1),
        ],
    )


def _launcher(folder, mode):
    require(mode in gate.MODES)
    launcher = folder / "launch.sh"
    data = launcher.read_text()
    payload = data[
        data.index('PATH="/usr/local/cuda/bin:$PATH" python -B -') : data.index(
            "\nBUILD\nJOINT\n"
        )
        + 7
    ]
    source = """    sed -i '/^srun -N/i source "$ATTEMPT/tools/prebuild.sh"'"""
    source += ' "$attempt/job"'
    command = "python -B -m scripts.openbind.profiling.tpf_concurrent_gate " + mode
    wrapper = f"""    sed -i 's|^srun -N|{command} srun -N|' "$attempt/job" """
    replace(
        launcher,
        LAUNCH,
        [
            (payload, "", 1),
            (
                "OF3_TPF_JOINT=$(mktemp",
                "OF3_COORDINATOR_START_NS=$(date +%s%N)\n"
                "export OF3_COORDINATOR_START_NS\n"
                "OF3_TPF_JOINT=$(mktemp",
                1,
            ),
            (source.rstrip(), source.rstrip() + "\n" + wrapper.rstrip(), 1),
        ],
    )


def stage(root, mode):
    require(mode in gate.MODES)
    folder = prior.stage(root)
    require(_manifest(folder) == BUNDLE)
    _rank(folder)
    _launcher(folder, mode)
    return folder


def _bindings(mode):
    require(mode in gate.MODES)
    # Reuse the exact 9799 launcher, manifest reader and forty-draw checks.
    return patch.multiple(prior, BUNDLE=BUNDLE, HELPERS=HELPERS[mode])


def launch(folder, node, mode, action):
    with _bindings(mode):
        prior.launch(folder, node, action)


def emit(mode):
    with _bindings(mode):
        code = prior.emit()
    line = '        build=read(attempt / "joint-build.json"),'
    require(
        code.count(line) == 1 and code.count("    rows = suite.tpf_joint_proofs(") == 1
    )
    return code.replace(
        "    rows = suite.tpf_joint_proofs(",
        "    from scripts.openbind.profiling import tpf_concurrent_gate\n"
        "    startup = tpf_concurrent_gate.export(attempt, int(job))\n"
        "    tpf_concurrent_gate.build.validate(startup['builder'], TEXT, int(job))\n"
        f"    require(startup['master']['mode'] == {mode!r})\n"
        "    rows = suite.tpf_joint_proofs(",
    ).replace(line, line + "\n        startup=startup,")


def timing(data, mode, job, receipt):
    return startup_clock(data, mode, job, receipt, prior.pins(), gate, training=False)


def startup_clock(data, mode, job, receipt, pins, gate, *, training):
    """Share clock ordering checks across the shadow and full training runs."""
    from scripts.openbind.profiling.hopper_checks import require

    build = gate.build
    require(type(training) is bool and (not training or mode == "concurrent"))
    require(type(data) is dict and data.keys() == {"master", "ranks", "builder"})
    clocks, ranks = data["master"], data["ranks"]
    row = build.validate(data["builder"], pins, job)
    require(build._receipts(row, pins) == receipt)
    require(
        type(clocks) is dict
        and clocks.keys() == {*gate.MASTER_CLOCKS, "mode", "job", "wrapper_ns"}
        and type(clocks["wrapper_ns"]) is int
        and 0 < clocks["wrapper_ns"] < 60 * 10**9
        and clocks["mode"] == mode
        and mode in gate.MODES
        and type(clocks["job"]) is int
        and clocks["job"] == job
        and all(type(clocks[k]) is int for k in gate.MASTER_CLOCKS)
        and clocks["launch"] == 0
        and row["published_ns"] < clocks["ready"] < gate.BUILD_LIMIT * 10**9
        and clocks["exit"] < (3600 if training else 1200) * 10**9
        and type(ranks) is list
        and len(ranks) == 8
    )
    srun, ready = clocks["srun"], clocks["ready"]
    if mode == "serial":
        require(ready < srun)
    else:
        require(0 < srun < ready)
    for rank in ranks:
        require(
            type(rank) is dict
            and rank.keys() == {*gate.RANK_CLOCKS, "shared_threads"}
            and all(type(v) is int for v in rank.values())
            and 0 <= rank["shared_threads"] <= 8
            and (not training or rank["shared_threads"] == 2)
            and rank["observed"] >= ready
        )
        sequence = [srun, *(rank[k] for k in gate.RANK_CLOCKS), clocks["exit"]]
        require(all(a < b for a, b in zip(sequence, sequence[1:], strict=False)))
    require(sum(r["shared_threads"] for r in ranks) == 16)
    last = {k: max(r[k] for r in ranks) for k in gate.RANK_CLOCKS}
    require(last["verified"] <= min(r["release"] for r in ranks))
    if mode == "concurrent":
        require(last["entry"] < ready)
    # Charge wall time to the last rank only. Waiting happens in parallel.
    return dict(
        wrapper_s=clocks["wrapper_ns"] / 1e9,
        cold_to_release_s=(clocks["wrapper_ns"] + last["release"]) / 1e9,
        builder_ready_s=ready / 1e9,
        srun_start_s=srun / 1e9,
        rank_setup_s=(last["arrival"] - srun) / 1e9,
        exposed_build_s=max(0, ready - last["arrival"]) / 1e9,
        gate_s=(last["release"] - max(ready, last["arrival"])) / 1e9,
        release_s=last["release"] / 1e9,
        from_srun_s=(last["release"] - srun) / 1e9,
        installed_s=last["installed"] / 1e9,
        slowest_install_s=max(r["installed"] - r["install"] for r in ranks) / 1e9,
        step_exit_s=clocks["exit"] / 1e9,
    )


def collect(data, job, mode):
    with _bindings(mode):
        checked = prior.collect({k: v for k, v in data.items() if k != "startup"}, job)
    startup = data["startup"]
    summary = timing(startup, mode, job, checked["build"])
    return dict(**checked, startup=startup, timing=summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=gate.MODES)
    cli.add_argument("node", nargs="?")
    flag = cli.add_mutually_exclusive_group()
    flag.add_argument("--check", action="store_true")
    flag.add_argument("--submit", action="store_true")
    flag.add_argument("--emit", action="store_true")
    flag.add_argument("--collect", type=int)
    args = cli.parse_args()
    if args.emit or args.collect is not None:
        if args.node:
            cli.error("No node expected when reading")
        if args.emit:
            print(emit(args.mode))
        else:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(
                json.dumps(
                    collect(data, args.collect, args.mode), indent=2, allow_nan=False
                )
            )
        return
    if not args.node:
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "trial", args.mode)
        launch(
            folder,
            args.node,
            args.mode,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
