"""Profile the exact live gate trial in a separate diagnostic allocation.

The latency wrapper installs its sampler and gradient-manager methods before
the observer attaches. The outer reduction span includes the correctness
cross-checks on steps 201–220. The inner span covers the flat path alone.
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import (
    allrank_stage,
    live_gate_stage,
    rerun,
    timeline_768,
)
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

RANK = "a3dbc0bff65fa845bb305f6aeea412819e116d8f17fa379f69ac75c8c9e4d0f1"
READER = "dc67df6a4e0e44921b6f46964e70577b730e40873971f2b3f0326515b5ff5bdf"
PLAN = "1d3489c5d0f434b2242e9e93c42ed18c44353466242a7931a48d5753b09391b5"
HELPERS = "0a30edec670992e52ece41e897d929dcb71fdca5d3da07d7f26820459a921654"
TIMELINE = "3fc9162a147c71b2a0640cc84bc4771cfb1d229a069b53dffbbc93cfd5690e60"


def observer(target):
    """Keep the control's shape window and add per-thread runqueue counters."""
    require(not target.exists() and not target.is_symlink())
    shutil.copyfile(rerun.HERE / timeline_768.NAME, target)
    allrank_stage.shape_source(target)
    replace(
        target,
        allrank_stage.TIMELINE,
        [
            (
                '        self.hook(trainer.strategy, "reduce")',
                """        from scripts.openbind.profiling import flat_postclip

        self.hook(trainer.strategy, "reduce")
        self.hook(model.grad_manager, "sync_and_average_grads",
                  "_sync_and_average_grads")
        self.hook(flat_postclip.FlatPostclip, "sync", "flat_sync")
        self.hook(flat_postclip.FlatPostclip, "_sum", "flat_sum")
        self.hook(flat_postclip, "normalize", "flat_normalize")""",
                1,
            ),
            ('            "_sync_and_average_grads",\n', "", 1),
            (
                "class Timeline:",
                """def scheduler():
    with open("/proc/thread-self/schedstat", "rb") as info:
        _, waiting, slices = map(int, info.read().split())
    return waiting, slices


class Timeline:""",
                1,
            ),
            (
                "row = [self.step, label, self.event()]",
                "row = [self.step, label, self.event(), scheduler()]",
                1,
            ),
            ("row.append(self.event())", "row.extend((scheduler(), self.event()))", 1),
            (
                "for step, label, begin, finish in self.pending:",
                """for step, label, begin, ready, done, finish in self.pending:
            _require(done[0] >= ready[0] and done[1] >= ready[1],
                     "Scheduler counters moved backwards")""",
                1,
            ),
            (
                "thread_ns=bc - ac,",
                """thread_ns=bc - ac,
                    runnable_ns=done[0] - ready[0],
                    slices=done[1] - ready[1],""",
                1,
            ),
        ],
    )


def stage(root):
    folder = live_gate_stage.stage(root)
    worker = folder / "stack_joint_pair_rank.py"
    source = folder / timeline_768.NAME
    observer(source)
    anchor = "from time import monotonic_ns"
    replace(
        worker,
        RANK,
        [
            (
                anchor,
                anchor
                + """

if __name__ == "__main__":
    from scripts.openbind.profiling import training_timeline

    training_timeline.profiler(int(os.environ["SLURM_PROCID"]), sys.argv, os.environ)
""",
                1,
            ),
            (
                "    with latency_trial.instrument(metrics, folder, rank, mode):",
                """    with (
        latency_trial.instrument(metrics, folder, rank, mode),
        training_timeline.instrument(metrics, folder, rank),
    ):""",
                1,
            ),
        ],
    )
    replace(
        folder / "stack_joint_pair.py",
        READER,
        [
            (RANK, rerun.sha(worker), 1),
            (
                'rerun.HERE / "live_gate.py"]',
                'rerun.HERE / "live_gate.py", rerun.HERE / "training_timeline.py"]',
                1,
            ),
            (
                "activation_gate=10456,",
                f'activation_gate=10456, timeline_sha256="{rerun.sha(source)}",',
                1,
            ),
            (
                "and rerun.sha(tools / ENTRY) == RANK",
                """and rerun.sha(tools / ENTRY) == RANK
        and rerun.sha(tools / "training_timeline.py") == plan["timeline_sha256"]""",
                1,
            ),
        ],
    )
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    cli.add_argument(
        "--wait-idle", action="store_true", help="Wait for the 10412 placement"
    )
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        cmd, dry, pins = allrank_stage.rehearsal(folder, args.node)
        require(pins == (PLAN, HELPERS, TIMELINE))
        if args.submit or args.check:
            live_gate_stage.base.clean.evidence()
            if args.wait_idle:
                require(args.node == "worker-3")
                live_gate_stage.wait_idle(args.node)
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"], cwd=folder, check=True
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
