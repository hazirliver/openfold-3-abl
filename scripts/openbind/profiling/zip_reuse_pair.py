"""Specialize a fresh D12 scheduled pair for exact eager loss reuse.

Use the common scheduled reader, launcher and worker in a disposable snapshot.
Both roles keep every checkpoint. Count the one preparation before the chunk
loop with a Python integer. Never inspect a tensor or synchronize the device.
"""

import json
import sys
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from textwrap import indent
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import rerun, zip_compare

graph = zip_compare.graph
require = graph.require
TOOLS = "scripts/openbind/profiling"
READER = "zip_suffix.py"
RANK = "zip_suffix_gc_rank.py"
HELPER = "zip_reuse_pair.py"
RUN = "run_pair.sh"
ORIGINAL = {
    RANK: rerun.ZIP_SUFFIX_GC_RANK_SHA256,
    READER: "8380d80c14b6ea245e926db74438ae2743030fb370c8a15e400e57101d0a6629",
    RUN: "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f",
}
PINS = {
    RANK: "ef5686c48326077cd82c29c591bbc50f3ea724a84ff12055b899228799988059",
    READER: "ab026039ce4d73ef5ae1be43afb78cf42bbb8c6920c9d521277642adb0866639",
    HELPER: rerun.sha(Path(__file__)),
}
LAUNCHER = "7a28fae6822104ecf3140eacefcc64af69488aaadb0ba324708cc586166b3ee2"
SOURCE = rerun.EXPERIMENTS["loss-reuse"]
FILES = [
    "892c4f53e3dff5e7824d390c696f33baa2a30221357fe5ee05696d7f40731f04",
    "2a06e25be0bd81b0a67470383fda260ad930bcd233cddf86e6a5c11ae6b27167",
]
CORE = "16977ecc46079397fa0455499ccd725638c604571d254d989225739b11662884"
PATCH = "8128b92e8b700bf60a9c74f9054f8412f6a2f5e87cf82818724aa75718c57856"
SIDES = zip_compare.SIDES
JOBS = [[side, "clean-1", "off"] for side in SIDES]


def validate_plan(plan, *, receiver=False):
    """Validate the one delta, then enforce the unchanged D12 decoder gates."""
    require(type(plan) is dict and receiver is True, "Expected background delivery")
    common = plan.copy()
    reverse = common.pop("suffix_first", False)
    extra = dict(
        eager_reuse_384=True,
        suffix_receiver_384=True,
        suffix_rank_sha256=rerun.ZIP_SUFFIX_RANK_SHA256,
        suffix_receiver_rank_sha256=rerun.ZIP_SUFFIX_RECEIVER_RANK_SHA256,
        suffix_gc_sha256=PINS[RANK],
        suffix_counts_sha256=rerun.GC_COUNTS,
        receiver_sha256=rerun.ZIP_RECEIVER_SHA256,
        patch_sha256=PATCH,
    )
    require(
        ("suffix_first" not in plan or reverse is True)
        and all(
            type(common.get(k)) is type(v) and common.pop(k) == v
            for k, v in extra.items()
        )
        and common.get("experiment") == "zip-wide-12"
        and common.get("jobs") == (JOBS[::-1] if reverse else JOBS)
        and common.get("changes") == {SOURCE: FILES}
        and common.get("launcher_sha256") == LAUNCHER
        and type(common.get("manifests")) is dict
        and common["manifests"].get("candidate/core") == CORE,
        "Expected one scheduled D12 eager reuse comparison",
    )
    common.update(
        jobs=graph.JOBS,
        changes={},
        manifests=common["manifests"] | {"candidate/core": graph.CORE["candidate"]},
    )
    return zip_compare.validate_plan(common)


def check_files(tools):
    require(
        not tools.is_symlink()
        and all(
            path.is_file() and not path.is_symlink() and rerun.sha(path) == pin
            for name, pin in PINS.items()
            for path in (tools / name,)
        ),
        "Changed eager reuse helpers",
    )


def dispatch_counts(calls, side):
    shared = {
        graph.GRAPH: 20,
        graph.CLIP: 1,
        "_combine_projections": 48,
        "_attention": 434,
        "_cueq_triangle_attn": 376,
        "_cueq_triangle_mult": 328,
    }
    require(
        side in SIDES
        and type(calls) is dict
        and all(type(n) is int for n in calls.values())
        and calls == shared | ({rerun.PREP_CALL: 1} if side == "candidate" else {}),
        "Unexpected eager reuse dispatch",
    )
    return shared


def verify(calls, side, log):
    from scripts.openbind.profiling import suite

    suite.check_suffix(log, 0)
    return dispatch_counts(calls, side), dict(
        retained_blocks=0,
        first_batch_preparations=calls.get(rerun.PREP_CALL, 0),
        first_batch_attention=calls["_attention"],
        first_batch_cueq_attention=calls["_cueq_triangle_attn"],
        first_batch_cueq_multiply=calls["_cueq_triangle_mult"],
    )


def validate_counts(row, rank, side):
    expected = int(side == "candidate")
    require(
        side in SIDES
        and type(rank) is int
        and rank in range(8)
        and type(row) is dict
        and row.keys() == {"rank", "counts"}
        and type(row["rank"]) is int
        and row["rank"] == rank
        and type(row["counts"]) is list
        and len(row["counts"]) == 200
        and all(
            pair == [i, expected] and all(type(n) is int for n in pair)
            for i, pair in enumerate(row["counts"], 201)
        ),
        "Invalid per-update preparation coverage",
    )
    return sum(n for _, n in row["counts"])


def check_attempt(attempt):
    check_files(attempt / "tools")
    paths = [attempt / f"rank-{r}/reuse-counts.json" for r in range(8)]
    job = attempt / "job"
    require(
        not job.is_symlink()
        and job.is_file()
        and job.read_text().count(f"exec python {TOOLS}/{RANK}") == 1
        and sorted(attempt.glob("rank-*/reuse*.json")) == paths
        and all(path.is_file() and path.resolve() == path for path in paths),
        "Unexpected eager reuse entry or coverage files",
    )
    return sum(
        validate_counts(graph.read(path), rank, attempt.parent.name)
        for rank, path in enumerate(paths)
    )


@contextmanager
def observe(attempt, rank, tools):
    from scripts.openbind import dispatch
    from scripts.openbind.profiling import zip_suffix

    side = attempt.parent.name
    require(
        side in SIDES
        and tools == attempt.parent / "src" / TOOLS
        and Path(dispatch.__file__).resolve() == tools.parent / "dispatch.py"
        and rerun.sha(Path(dispatch.__file__)) == zip_suffix.DISPATCH_SHA,
        "Unexpected dispatch module or role",
    )
    rows = []
    calls = 0
    active = False
    candidate = side == "candidate"

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            from openfold3.core.loss import diffusion

            super().on_train_start(trainer, pl_module)
            target = "_prepare_lddt_reuse"
            require(
                trainer.global_step == 200
                and trainer.world_size == 8
                and trainer.local_rank == trainer.global_rank == rank
                and Path(diffusion.__file__).resolve()
                == attempt.parent / "src" / SOURCE
                and rerun.sha(Path(diffusion.__file__)) == FILES[SIDES.index(side)]
                and hasattr(diffusion, target) == candidate,
                "Unexpected eager reuse source, rank or start step",
            )
            if candidate:
                prepare = getattr(diffusion, target)

                @wraps(prepare)
                def counted(*args, **kwargs):
                    nonlocal calls
                    require(active, "Preparation outside training update")
                    calls += 1
                    self.record(rerun.PREP_CALL)
                    return prepare(*args, **kwargs)

                hooks.enter_context(patch.object(diffusion, target, counted))

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal active
            require(not active and batch_idx == len(rows), "Disordered update")
            active = True
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal active, calls
            step = trainer.global_step
            require(
                active
                and step == batch_idx + 201 == len(rows) + 201
                and calls == int(candidate),
                "Wrong number of eager preparations",
            )
            rows.append([step, calls])
            active, calls = False, 0
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    with ExitStack() as hooks, patch.object(dispatch, "DispatchCounts", Counts):
        yield
        require(not active and calls == 0, "Unfinished update")
    record = dict(rank=rank, counts=rows)
    validate_counts(record, rank, side)
    with (attempt / f"rank-{rank}/reuse-counts.json").open("x") as stream:
        json.dump(record, stream)


def _overlay(name, source):
    """All anchors below refer to fixed input and output file digests."""

    def change(old, new):
        nonlocal source
        require(source.count(old) == 1, "Unexpected reuse overlay anchor")
        source = source.replace(old, new)

    def section(start, end):
        return source[source.index(start) : source.index(end, source.index(start))]

    if name == RUN:
        change(
            "Depth-12 checkpoint suffix comparison", "Depth-12 eager reuse comparison"
        )
        return source
    if name == RANK:
        change("the retention role", "the reuse role")
        change("scheduled retention sources", "scheduled reuse sources")
        change("    modules = (", "    modules = (\n        zip_suffix.reuse,")
        measure = section(
            "        zip_gc_clean_rank.measure(", "\n\n    zip_suffix_rank.run("
        )
        change(
            measure,
            "        with zip_suffix.reuse.observe(attempt, rank, tools):\n"
            + indent(measure, "    "),
        )
    else:
        require(name == READER, "Unknown overlay")
        change(
            section('"""Verify one', "import json"),
            '"""Verify one 384-token scheduled eager reuse pair. '
            'Control job first."""\n\n',
        )
        change(
            section("SOURCE = rerun.", "DISPATCH_SHA = "),
            "from scripts.openbind.profiling import zip_reuse_pair as reuse\n"
            "SOURCE, PATCH, CORE, FILES = reuse.SOURCE, reuse.PATCH, "
            "reuse.CORE, reuse.FILES\n",
        )
        change(
            section("def validate_plan(", "def check_dependency("),
            "validate_plan = reuse.validate_plan\n\n\n",
        )
        change(
            "def check_receiver(tools, plan):",
            "def check_receiver(tools, plan):\n    reuse.check_files(tools)",
        )
        change(
            section("def dispatch_counts(", "def arm("),
            "dispatch_counts, _verify = reuse.dispatch_counts, reuse.verify\n\n\n",
        )
        change(
            "    return result, data, identity",
            '    result["preparations"] = reuse.check_attempt(attempt)\n'
            "    return result, data, identity",
        )
        change("dict(suffix_smoke_job=9034)", "dict(reuse_smoke_job=9604)")
        change('metadata["suffix_first"]', 'metadata["reuse_first"]')
        change('metadata["suffix_gc"]', 'metadata["reuse_gc"]')
        change('result["suffix_receiver_384"]', 'result["reuse_receiver_384"]')
        source = source.replace("retention", "reuse").replace("suffix_job", "reuse_job")
        change("Unexpected suffix patch", "Unexpected reuse patch")
        change("control and suffix jobs", "control and reuse jobs")
        change("ZIP suffix verification", "ZIP reuse verification")
    compile(source, name, "exec")
    return source


def _replace(path):
    name = path.name
    require(
        not path.is_symlink()
        and path.stat().st_nlink == 1
        and rerun.sha(path) == ORIGINAL[name],
        "Expected a fresh private copy",
    )
    path.write_text(_overlay(name, path.read_text()))


def adapt(root, plan):
    """Specialize both staged readers and keep one identical collection schedule."""
    require(
        plan.get("suffix_pair_384") is True
        and "eager_reuse_384" not in plan
        and plan.get("suffix_gc_sha256") == ORIGINAL[RANK]
        and plan.get("launcher_sha256") == ORIGINAL[RUN]
        and not (root / "submission").exists(),
        "Expected a fresh scheduled comparison",
    )
    updated = dict(
        plan,
        eager_reuse_384=True,
        suffix_gc_sha256=PINS[RANK],
        launcher_sha256=LAUNCHER,
        manifests=plan["manifests"].copy(),
    )
    del updated["suffix_pair_384"]
    mode = validate_plan(updated, receiver=True)
    graph.sources(root, plan)
    delta = root / "candidate.patch"
    require(
        not delta.is_symlink() and rerun.sha(delta) == PATCH, "Unexpected reuse patch"
    )
    for side, digest in zip(SIDES, FILES, strict=True):
        base = root / side
        src = base / "src"
        tools = src / TOOLS
        require(rerun.sha(src / SOURCE) == digest, "Changed reuse implementation")
        zip_compare.check_helpers(src, mode.experiment)
        manifest = base / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        for name in (RANK, READER):
            _replace(tools / name)
        with (tools / HELPER).open("xb") as dst:
            dst.write(Path(__file__).read_bytes())
        check_files(tools)
        keys.add(f"{TOOLS}/{HELPER}")
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        updated["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    _replace(root / RUN)
    validate_plan(updated, receiver=True)
    graph.sources(root, updated)
    plan.update(updated)
    del plan["suffix_pair_384"]
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
