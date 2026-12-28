"""Isolated seed-43 adaptation of the batched 9588/9589 pair."""

import json
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_adds_pair_prepare as base
from scripts.openbind.profiling.stack_seed_stage import replace_once

HERE = Path(__file__).resolve().parent
TOOLS = Path("scripts/openbind/profiling")
FILES = ("stack_seed_audit.py", "stack_seed_evidence.py", "stack_seed_pair.py")
REF = "from scripts.openbind.profiling import "
PARENT = "f\"parent-cueq-384-{plan['parent_job']}\""
OLD_PARENT = '("parent-native-384-8433" if world == 16 else "parent-cueq-384-8051")'
SEEDS = "        seed=42,\n        data_seed=42,"
SHAPE = "$FIRST:$LAST == 232:238 && $OF3_AUDIT_RANKS == 8 && $OF3_TRAIN_SEED == "
PAIR = REF + "stack_adds_pair\n"
PRIVATE = REF + "stack_seed_pair as stack_adds_pair\n"
POSTCHECK = (
    "if suite.receiver_evidence(plan, Path(sys.argv[1])) != "
    "suite.receiver_evidence(plan, reference, reference=True):\n"
    '    raise ValueError("Compiled dispatch or heights differ from 9310")'
)
WORKER = {
    "stack_adds_pair_rank.py": {
        REF + "stack_adds_pair as pair": REF + "stack_seed_pair as pair",
        'OF3_TRAIN_SEED="42"': 'OF3_TRAIN_SEED="43"',
        'PARENT="parent-cueq-384-8051"': "PARENT=" + PARENT,
    },
    "queue_thread.py": {
        "data.data_seed == 42": "data.data_seed == 43",
        "sampler.seed == 42": "sampler.seed == 43",
    },
    "stack_placement.py": {
        OLD_PARENT: PARENT,
        SEEDS: SEEDS.replace("42", "43"),
        'audit["audit"] == "audit-8050"': 'audit["audit"] == "audit-9635"',
    },
    "receiver_pair.py": {
        "    calls, heights = suite.receiver_evidence(plan, run)": "    "
        + REF
        + "stack_seed_evidence\n"
        + "    calls, heights = stack_seed_evidence.receiver_evidence(plan, run)",
        "Unmatched 9310 run identity": "Unmatched seed-43 run identity",
    },
    "launch.sh": {
        SHAPE + "42": SHAPE + "43",
        PAIR: PRIVATE,
        POSTCHECK: REF
        + "stack_seed_pair\n"
        + "stack_seed_pair.postcheck(plan, Path(sys.argv[1]), reference)",
    },
}
PARENT_CHECK = "os.environ['PARENT'] != "
RUNTIME = "\n      or os.environ['RUNTIME']"
AUDIT = "stage / os.environ['AUDIT_768'] != stage / 'audit-"
LAUNCHER = {
    PAIR: PRIVATE,
    PARENT_CHECK + "'parent-cueq-384-8051'" + RUNTIME: PARENT_CHECK
    + "'parent-cueq-384-'+str(p['parent_job'])"
    + RUNTIME,
    AUDIT + "8050'": AUDIT + "9635'",
    "   suite.receiver_evidence(p, reference, reference=True)": "   "
    + REF
    + "stack_seed_evidence\n"
    + "   stack_seed_evidence.receiver_evidence(p, reference, reference=True)",
}


def rewrite(path, replacements):
    text = path.read_text()
    for old, new in replacements.items():
        text = replace_once(text, old, new)
    if path.suffix == ".py":
        compile(text, path.name, "exec")
    path.write_text(text)


def build(root, parent, receipt):
    return prepare(root, parent, receipt, loop=True)


def prepare(root, parent, receipt, *, loop):
    """Prepare the seed bridge. Callers must bind the matching optimizer reader."""
    root = Path(root)
    if any(root.iterdir()):
        raise ValueError("Expected a fresh seed comparison directory")
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="turbo",
        crop=768,
        candidate_name="stack-compile",
        experiment="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        receiver_pair=True,
        receiver_loop=loop,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    base.adapt(root, plan)
    rewrite(root / "run_pair.sh", LAUNCHER)
    for side in ("candidate", "baseline"):
        src = root / side / "src"
        manifest = root / side / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        for filename, mapping in WORKER.items():
            path = src / TOOLS / filename
            if str(TOOLS / filename) not in keys:
                raise ValueError("Missing staged helper")
            rewrite(path, mapping)
        for filename in FILES:
            target = src / TOOLS / filename
            if target.exists():
                raise ValueError("Duplicate seed helper")
            copyfile(HERE / filename, target)
            keys.add(str(TOOLS / filename))
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    tools = root / "candidate/src" / TOOLS
    plan.update(
        train_seed=43,
        parent_job=parent,
        audit384_job=9634,
        audit_job=9635,
        seed_receipt_sha256=receipt,
        adds_rank_sha256=rerun.sha(tools / "stack_adds_pair_rank.py"),
        receiver_sha256=rerun.sha(tools / "queue_thread.py"),
        launcher_sha256=rerun.sha(root / "run_pair.sh"),
    )
    base.pair.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
