"""Adapt only a fresh, validated scale snapshot for matched 2×8 delivery."""

import shutil
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling.zip16_receive_prepare import (
    TOOLS,
    change,
    expand_rank_guards,
)

EXTRA = (
    "queue_thread.py",
    "receive_rank.py",
    "stack16_delivery_rank.py",
    "stack16_delivery.py",
    "hopper_tails.py",
)
require = graph_depth.require
ROLE = "[[ $RUN_KEY == candidate-scale-sync || $RUN_KEY == candidate-scale-receive ]]"
GUARD = "elif [[ -e $tools/receive_rank.py ]]; then"
ENTRY = r"""elif [[ -s $tools/stack16_delivery_rank.py ]]; then
    [[ -s $tools/receive_rank.py && -s $tools/queue_thread.py && -s $tools/stack16.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 2:8 ]]
    [[ $crop == 768 && $arm == turbo && $OF3_AUDIT_RANKS == 16 ]]
    [[ $RUN_KEY == candidate-scale-sync && -z ${AFTER_OK:-} ||
       $RUN_KEY == candidate-scale-receive && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    old='exec python scripts/openbind/pilot_rank.py'
    new='exec python scripts/openbind/profiling/stack16_delivery_rank.py'
    [[ $(grep -Fc "$old" "$attempt/job") == 1 ]]
    sed -i "s|$old|$new|" "$attempt/job"
    [[ $(grep -Fc "$new" "$attempt/job") == 1 ]]
"""
DONE = """[[ -s candidate/plan/candidate-scale-sync ]]
[[ -s candidate/plan/candidate-scale-receive ]]
[[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
echo "Two-host 768 delivery comparison in $PAIR_ROOT/submission/ids"
exit 0
"""


def install(src):
    tools = src / TOOLS
    for name in EXTRA:
        file = tools / name
        expected = rerun.HERE / name
        if file.exists():
            require(
                name == "hopper_tails.py" and rerun.sha(file) == rerun.sha(expected),
                "Unexpected duplicate helper",
            )
        else:
            shutil.copyfile(expected, file)
    queue, receiver = tools / "queue_thread.py", tools / "receive_rank.py"
    require(
        rerun.sha(queue) == rerun.RECEIVER_SHA256
        and rerun.sha(receiver) == rerun.RECEIVE_RANK_SHA256,
        "Changed depth-8 receiver",
    )
    expand_rank_guards(queue, receiver)
    change(
        tools / "launch.sh",
        {
            GUARD: ENTRY + GUARD,
            "if [[ $RUN_KEY == candidate-scale ]]; then": f"if {ROLE}; then",
            "if [[ ${RUN_KEY:-} == candidate-scale ]]; then": f"if {ROLE}; then",
            "rerun.validate_stack16(plan)": (
                "from scripts.openbind.profiling import stack16_delivery\n"
                "plan = stack16_delivery.normalized(plan)\n"
                "rerun.validate_stack16(plan)"
            ),
            "\nSCALE\nfi": r"""
SCALE
    python -m scripts.openbind.profiling.stack16_delivery \
        "$PAIR_ROOT" "$ATTEMPT" "$RUN_KEY"
fi""",
        },
    )


def adapt(root, plan):
    from scripts.openbind.profiling import stack16_delivery as delivery

    require(
        plan["case"] == "candidate-scale"
        and not root.is_symlink()
        and not (root / "submission").exists()
        and not any((root / s / "plan").exists() for s in ("baseline", "candidate")),
        "Expected a clean unlaunched scale pair",
    )
    rerun.validate_stack16(plan)
    graph_depth.sources(root, plan)
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        install(src)
        manifest = root / side / "preflight/helpers"
        paths = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        paths.update(f"{TOOLS}/{name}" for name in EXTRA)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in paths})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    change(
        launcher,
        {
            " rerun.validate_stack16(p)": (
                " from scripts.openbind.profiling import stack16_delivery\n"
                " stack16_delivery.stage(Path.cwd(),p)"
            ),
            "  if p['case']=='candidate-scale':": (
                "  stack16_delivery.preflight(root,stage)\n"
                "  if p['case']=='stack16-delivery':"
            ),
        },
    )
    # This snapshot is only for the validated two-job queue.
    body, marker, _ = launcher.read_text().partition(
        "if [[ -e candidate/plan/candidate-scale ]]; then"
    )
    require(marker and body.endswith("fi\n"), "Missing scale ledger check")
    launcher.write_text(body + DONE)
    plan.update(delivery.fields(), launcher_sha256=rerun.sha(launcher))
    delivery.stage(root, plan)
