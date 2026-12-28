"""Stage a detached verification on five steps of the 384 graph loop.

The training core is unchanged. The private profiling package has a second
copy of one module, used only after backward with the observed upstream.
"""

import shutil
import sys
import tempfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import rerun

require = graph.require
TOOLS = "scripts/openbind/profiling"
TARGET = rerun.EXPERIMENTS["loss-reuse"]
STOCK = "892c4f53e3dff5e7824d390c696f33baa2a30221357fe5ee05696d7f40731f04"
VARIANT = "2a06e25be0bd81b0a67470383fda260ad930bcd233cddf86e6a5c11ae6b27167"
PATCH = "9a9b89e94432ea9f158017cb04eee2f1f81298d37a22ac910b530427d9adba19"
GRAPH = "273d6fc07039d08e616c99402f2579b7aa472e31f3b0159c224967e0c805103e"
SOURCES = {
    "trace_rank.py": "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027",
    "prefix.py": "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4",
}
CHECK = "zip_reuse_check.py"
CHECK_SHA = "08194b21385ab5cac18501e9ef36b9605cf2238b1fb8ba77f1f5e01142d3c453"
PREPARE = "zip_reuse_prepare.py"
VARIANT_FILE = "zip_reuse_variant.py"


def pins():
    require(rerun.sha(rerun.HERE / CHECK) == CHECK_SHA, "Changed reuse checks")
    return {
        VARIANT_FILE: VARIANT,
        CHECK: CHECK_SHA,
        PREPARE: rerun.sha(rerun.HERE / PREPARE),
    }


def validate(plan, *, staged=True):
    expected = dict(
        case="candidate-smoke",
        jobs=[["candidate", "candidate-smoke", "markers"]],
        experiment="graph-loop",
        name="graph-loop",
        backend="cueq",
        candidate_backend="cueq",
        reference=rerun.BASE,
        candidate_head=rerun.BASE,
        crop=384,
        nodes=1,
        per_node=8,
        train_seed=42,
        first=203,
        last=203,
        stop=205,
        rank=0,
        shared_readinto=True,
        shared_prefetch=12,
        turbo_runtime=8399,
        loader_sha256=rerun.READER_LOADERS[12],
        reader_sha256=rerun.READER_SHA256,
        expected_calls=[graph.CLIP, graph.GRAPH],
        patch_sha256=GRAPH,
    )
    if staged:
        expected["detached_reuse"] = pins()
    manifest = plan["manifests"]
    require(
        plan.keys() == expected.keys() | {"manifests", "changes", "launcher_sha256"}
        and all(type(plan[k]) is type(v) and plan[k] == v for k, v in expected.items())
        and set(plan["changes"])
        == {rerun.EXPERIMENTS[k] for k in rerun.GROUPS["graph-loop"]}
        and manifest["candidate/core"] == graph.CORE["candidate"]
        and manifest["baseline/core"]
        == "9be44bd254b70472a34e3a540c9f30aef90cde7fff6149e0b0655de9456e00aa"
        and manifest["candidate/helpers"] == manifest["baseline/helpers"],
        "Expected a five-update 384 graph-loop smoke at depth 12",
    )


def install(trainer, rank, step):
    from openfold3.core.loss import diffusion
    from scripts.openbind.profiling import zip_reuse_check, zip_reuse_variant

    require(
        trainer.world_size == 8
        and trainer.global_rank == trainer.local_rank == rank
        and rerun.sha(Path(diffusion.__file__)) == STOCK
        and rerun.sha(Path(zip_reuse_variant.__file__)) == VARIANT,
        "Changed diffusion module or rank",
    )
    return zip_reuse_check.install(diffusion, zip_reuse_variant, rank=rank, step=step)


def finish(root, attempt):
    from scripts.openbind.profiling import zip_reuse_check

    plan = graph.read(root / "plan.json")
    validate(plan)
    graph.sources(root, plan)
    tools = attempt / "tools"
    require(
        rerun.sha(root / "candidate.patch") == GRAPH
        and attempt.parent == root / "candidate"
        and all(
            (tools / name).resolve() == tools / name
            and rerun.sha(tools / name)
            == rerun.sha(root / "candidate/src" / TOOLS / name)
            for name in (*SOURCES, *pins())
        ),
        "Misplaced or inconsistent smoke helpers",
    )
    files = [attempt / f"rank-{i}/reuse-checks.json" for i in range(8)]
    require(sorted(attempt.glob("rank-*/reuse-check*.json")) == files, "Missing rank")
    result = []
    for rank, path in enumerate(files):
        require(path.resolve() == path, "Linked evidence")
        rows = graph.read(path)
        require(type(rows) is list and len(rows) == 5, "Incomplete reuse proof")
        result.extend(
            zip_reuse_check.validate(row, rank=rank, step=i)
            for i, row in enumerate(rows, 201)
        )
    return result


START = """            from scripts.openbind.profiling import zip_reuse_prepare as reuse
            if step == 201:
                self.reuse_rows = []
                root = Path(os.environ["PAIR_ROOT"])
                reuse.validate(json.loads((root / "plan.json").read_text()))
            self.reuse_probe = reuse.install(trainer, rank, step)
"""
END = """            self.reuse_rows.append(self.reuse_probe.close())
            del self.reuse_probe
            if step == 205:
                with (out / "reuse-checks.json").open("x") as stream:
                    json.dump(self.reuse_rows, stream, allow_nan=False)
"""
ABORT = """            if hasattr(self, "reuse_probe"):
                self.reuse_probe.remove()
"""
VERIFY = """    from scripts.openbind.profiling import zip_reuse_prepare
    stage = Path(os.environ["STAGE"])
    require(
        world == 8 and os.environ["SLURM_NTASKS"] == "8"
        and os.environ["SLURM_JOB_NUM_NODES"] == "1"
        and os.environ["PARENT"] == "parent-cueq-384-8051"
        and os.environ["ARM"] == "cueq" and os.environ["MODE"] == "markers"
        and audit == stage / "audit-8047"
        and reference == stage / "runs/compare-cueq-384-8053",
        "Unexpected reuse reference or placement",
    )
    zip_reuse_prepare.finish(Path(os.environ["PAIR_ROOT"]), Path(os.environ["ATTEMPT"]))
"""
EDITS = {
    "trace_rank.py": [
        (
            "            super().on_train_batch_start(trainer, pl_module,"
            " batch, batch_idx)",
            START,
        ),
        ("        def on_exception(self, trainer, pl_module, exception):", ABORT),
        ("            global step, cycle, capture, phase_timer", END),
    ],
    "prefix.py": [('    suite.check_graph_loop(plan, "candidate", dispatch)', VERIFY)],
}


def _stage(src):
    tools = src / TOOLS
    for name, edits in EDITS.items():
        file = tools / name
        require(rerun.sha(file) == SOURCES[name], "Changed smoke helper")
        text = file.read_text()
        for anchor, added in edits:
            require(text.count(anchor + "\n") == 1, "Unexpected hook")
            text = text.replace(anchor + "\n", anchor + "\n" + added)
        compile(text, name, "exec")
        file.write_text(text)
    for name in (CHECK, PREPARE):
        with (tools / name).open("xb") as f:
            f.write((rerun.HERE / name).read_bytes())
    require(
        rerun.sha(src / TARGET) == STOCK
        and rerun.sha(rerun.HERE / "loss-reuse.patch") == PATCH,
        "Changed reuse input",
    )
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / TARGET
        file.parent.mkdir(parents=True)
        shutil.copyfile(src / TARGET, file)
        rerun.apply_experiment(Path(tmp), {TARGET: STOCK}, "loss-reuse")
        with (tools / VARIANT_FILE).open("xb") as f:
            f.write(file.read_bytes())
    require(
        all(rerun.sha(tools / name) == sha for name, sha in pins().items()),
        "Unexpected reuse implementation",
    )


def adapt(root, plan):
    validate(plan, staged=False)
    graph.sources(root, plan)
    require(
        not (root / "submission").exists()
        and rerun.sha(root / "candidate.patch") == GRAPH,
        "Expected fresh graph-loop staging",
    )
    for side in graph.DEPTHS:
        base = root / side
        src = base / "src"
        manifest = base / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        _stage(src)
        keys.update(f"{TOOLS}/{name}" for name in pins())
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    plan["detached_reuse"] = pins()
    validate(plan)
    graph.sources(root, plan)
