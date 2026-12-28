"""Local builder only. Adapt clean ZIP snapshots, never the checkout."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

if not __package__:  # Direct invocation of the sibling rerun.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import rerun, zip16_stage
from scripts.openbind.profiling.graph_depth import require

HERE = rerun.HERE
TOOLS = zip16_stage.TOOLS
EXTRA = (
    "zip16_compare.py",
    "zip16_receive.py",
    "zip16_receive_rank.py",
    "queue_thread.py",
    "receive_rank.py",
)


def change(path, edits):
    text = path.read_text()
    for old, new in edits.items():
        count = 2 if old == "0 <= rank < 8" else 1
        require(text.count(old) == count, "Unexpected snapshot source")
        text = text.replace(old, new)
    path.write_text(text)


def handoff(src):
    """Start from the verified 384 receiver and scale only the rank guards."""
    tools = src / TOOLS
    for name in EXTRA:
        require(not (tools / name).exists(), "Unexpected staged helper")
        shutil.copyfile(HERE / name, tools / name)
    subprocess.run(
        ["git", "apply", "--directory=" + TOOLS, HERE / "receiver-384.patch"],
        check=True,
        cwd=src,
    )
    queue = tools / "queue_thread.py"
    receiver = tools / "receive_rank.py"
    require(
        rerun.sha(queue) == rerun.ZIP_RECEIVER_SHA256
        and rerun.sha(receiver) == rerun.RECEIVE_RANK_SHA256,
        "Changed single-host receiver",
    )
    expand_rank_guards(queue, receiver)


def expand_rank_guards(queue, receiver):
    """Use both full nodes while preserving the pinned loader depth."""
    change(
        queue,
        {
            "trainer.num_nodes == 1": "trainer.num_nodes == 2",
            "trainer.num_devices == trainer.world_size == 8": (
                "trainer.num_devices == 8 and trainer.world_size == 16"
            ),
            "trainer.global_rank == trainer.local_rank == self.rank": (
                "trainer.global_rank == self.rank and "
                "trainer.local_rank == self.rank % 8"
            ),
            "torch.cuda.current_device() == self.rank": (
                "torch.cuda.current_device() == self.rank % 8"
            ),
            "data.epoch_len == 1600": "data.epoch_len == 3200",
            "sampler.num_replicas == 8": "sampler.num_replicas == 16",
            "0 <= rank < 8": "0 <= rank < 16",
            "for i in range(8)]": "for i in range(16)]",
            'sorted(attempt.glob("rank-*/receiver.json")) == files': (
                'set(attempt.glob("rank-*/receiver.json")) == set(files)'
            ),
        },
    )
    change(
        receiver,
        {
            "rank in range(8)": "rank in range(16)",
            "trainer.world_size == 8": "trainer.world_size == 16",
            "trainer.global_rank == trainer.local_rank == rank": (
                "trainer.global_rank == rank and trainer.local_rank == rank % 8"
            ),
        },
    )


# Preserve the normal 16-rank time cap, audit and placement guards.
RECEIVER_GUARD = (
    "[[ -e $tools/zip_receive_rank.py && ! -e $tools/zip_suffix_gc_rank.py ]]; then"
)
ENTRY = r"""if [[ -e $tools/zip16_receive_rank.py ]]; then
    [[ -s $tools/zip16_receive.py && -s $tools/zip16_stage.py ]]
    [[ -s $tools/receive_rank.py && -s $tools/queue_thread.py ]]
    [[ $OF3_SHARED_GRAPH_LOOP == 1 && $RUN_KEY == clean-1 && $DETAIL_RANK == 0 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && -z ${OF3_REPLAY:-} ]]
    [[ $C == "$PAIR_ROOT/baseline" && -z ${AFTER_OK:-} ||
       $C == "$PAIR_ROOT/candidate" && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    old='exec python scripts/openbind/pilot_rank.py'
    new='exec python scripts/openbind/profiling/zip16_receive_rank.py'
    [[ $(grep -Fc "$old" "$attempt/job") == 1 ]]
    sed -i "s|$old|$new|" "$attempt/job"
    [[ $(grep -Fc "$new" "$attempt/job") == 1 ]]
"""


def build(root, *, bounded=False):
    require(not root.is_symlink(), "Unexpected staging link")
    root.mkdir(mode=0o700, exist_ok=True)
    require(not any(root.iterdir()), "Expected an empty private directory")
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        zip_wide_12=True,
        zip16_pair=True,
        turbo_runtime=8399,
    )
    plan.update(nodes=2, per_node=8, train_seed=42, parent_job=8433, audit_job=8431)
    return adapt(root, plan, bounded=bounded)


def adapt(root, plan, *, bounded=False):
    """Convert a fresh, validated two-host comparison in place before rehearsal."""
    from scripts.openbind.profiling import zip16_receive

    require(
        type(bounded) is bool
        and not root.is_symlink()
        and not (root / "submission").exists()
        and not any((root / side / "plan").exists() for side in zip16_receive.SIDES),
        "Expected an unlaunched comparison",
    )
    zip16_stage.stage(root, plan)
    for side in zip16_receive.SIDES:
        src = root / side / "src"
        handoff(src)
        if bounded:
            # Leave worker verification and the sync/receive role map unchanged.
            rank = src / TOOLS / "zip16_receive_rank.py"
            require(
                rerun.sha(rank) == zip16_receive.PINS[rank.name],
                "Unexpected original receiver entry",
            )
            change(
                rank,
                {
                    "def wide(target):": "def bounded(target):",
                    '"_config", wide)': '"_config", bounded)',
                    'return attempt, "candidate", rank': (
                        'return attempt, "baseline", rank'
                    ),
                },
            )
        change(
            src / TOOLS / "launch.sh",
            {
                # Keep the existing single-host branch and its suffix exclusion intact.
                f"\nif {RECEIVER_GUARD}\n": f"\n{ENTRY}elif {RECEIVER_GUARD}\n",
                "python -m scripts.openbind.profiling.zip_compare ": (
                    "python -m scripts.openbind.profiling.zip16_receive "
                ),
            },
        )
        manifest = root / side / "preflight/helpers"
        paths = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        paths.update(f"{TOOLS}/{name}" for name in EXTRA)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in paths})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    change(
        launcher,
        {
            "from scripts.openbind.profiling import rerun, zip16_stage": (
                "from scripts.openbind.profiling import rerun, zip16_receive"
            ),
            "zip16_stage.stage(Path.cwd(), p)": "zip16_receive.stage(Path.cwd(), p)\n"
            " if Path(os.environ['STAGE']) != Path.cwd():\n"
            "  zip16_receive.preflight(Path.cwd(), Path(os.environ['STAGE']))",
            "Two-host decoder comparison": "Two-host delivery comparison",
        },
    )
    markers = zip16_receive.BOUNDED_MARKERS if bounded else zip16_receive.MARKERS
    plan.update(markers, launcher_sha256=rerun.sha(launcher))
    zip16_receive.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
