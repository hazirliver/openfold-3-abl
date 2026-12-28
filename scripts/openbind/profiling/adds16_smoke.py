"""Compare stock and fused additions against the live backward on 16 ranks.

The compiled 9367 workload runs unchanged for updates 201–205. The detached
comparisons use its upstream gradients. Nothing in this run estimates speed.
"""

import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import adds16_proof, rerun, stack16, suite
from scripts.openbind.profiling.graph_depth import read, require, sources

TOOLS = Path("scripts/openbind/profiling")
ENTRY = "adds16_smoke.py"
PROOF = "85eca34e8511f1058cd13166706c876bf6f76100725553f1e3843522377896ba"
EXTRA = (
    ENTRY,
    "adds16_proof.py",
    "stack16_delivery.py",
    *(name for name, _ in rerun.adds_helpers(True).values()),
)


def fields():
    return {
        "stack16_adds": True,
        "adds16_proof_sha256": PROOF,
        **{k + "_sha256": v for k, (_, v) in rerun.adds_helpers(True).items()},
    }


def normalized(plan):
    """Only the instrumentation keys may differ from the 9367 schedule."""
    required = fields()
    require(
        plan.get("case") == "candidate-smoke"
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in required.items()
        ),
        "Wrong addition check or helper digests",
    )
    original = {k: v for k, v in plan.items() if k not in required}
    rerun.validate_stack16(original)
    return original


def validate_plan(plan):
    normalized(plan)


def stage(root, plan):
    validate_plan(plan)
    sources(root, plan)
    tools = root / "candidate/src" / TOOLS
    rerun.adds_files(tools, control=True)
    require(
        not (root / "candidate.patch").is_symlink()
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and rerun.sha(tools / ENTRY) == rerun.sha(rerun.HERE / ENTRY)
        and rerun.sha(tools / "adds16_proof.py") == PROOF
        and not (tools / "receive_rank.py").exists(),
        "Wrong ordered addition prefix or observer",
    )


def _install(tools):
    from scripts.openbind.profiling.snapshot_edits import replace

    for name in EXTRA:
        require(not (tools / name).exists(), "Observer path already occupied")
        shutil.copyfile(rerun.HERE / name, tools / name)
    # Keep the 9513 verifier and its source hash intact. Only the selector
    # in this private rank process sees the 16-rank sampling schedule.
    placement = (
        "trainer.world_size != 8\n"
        "                        or trainer.global_rank != rank\n"
        "                        or rerun.sha(Path(verify_bias_adds.__file__))"
    )
    replace(
        tools / "trace_rank.py",
        "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027",
        [
            (
                "                    rerun.validate_adds(plan)",
                " " * 20
                + """from scripts.openbind.profiling import adds16_smoke
                    adds16_smoke.validate_plan(plan)
                    if not hasattr(self, "grad_probe") or self.update_checks != []:
                        raise ValueError("Missing pair backward checks")
                    verify_bias_adds.positions = adds16_smoke.adds16_proof.positions""",
                1,
            ),
            (
                placement,
                placement.replace("!= 8", "!= 16"),
                1,
            ),
        ],
    )
    before = '    plan = json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json")'
    before += ".read_text())"
    replace(
        tools / "prefix.py",
        "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4",
        [
            (
                before,
                before
                + """
    from scripts.openbind.profiling import adds16_smoke
    adds16_smoke.stage(Path(os.environ["PAIR_ROOT"]), plan)
    adds16_smoke.adds16_proof.collect(Path(os.environ["ATTEMPT"]))
    plan = adds16_smoke.normalized(plan)""",
                1,
            ),
        ],
    )


def adapt(root, plan):
    """Install only in a new private 16-rank smoke campaign."""
    from scripts.openbind.profiling.snapshot_edits import replace

    root = Path(root)
    rerun.validate_stack16(plan)
    require(
        plan["case"] == "candidate-smoke"
        and root.resolve(strict=True) == root
        and {p.name for p in root.iterdir()}
        == {"candidate", "baseline", "plan.json", "candidate.patch", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        ),
        "Expected an unused 16-rank smoke",
    )
    sources(root, plan)
    rerun.adds_files(rerun.HERE, control=True)
    require(
        rerun.sha(rerun.HERE / "adds16_proof.py") == PROOF, "Changed addition collector"
    )
    plan.update(fields())
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        _install(src / TOOLS)
        manifest = root / side / "preflight/helpers"
        names = {s.split("  ", 1)[1] for s in manifest.read_text().splitlines()}
        names.update(str(TOOLS / name) for name in EXTRA)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in names})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    replace(
        launcher,
        "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f",
        [
            (
                " rerun.validate_stack16(p)",
                " from scripts.openbind.profiling import adds16_smoke\n"
                " adds16_smoke.stage(Path.cwd(),p)",
                1,
            ),
            (
                "  stack16.schedule(stage)\n  if p['case']=='candidate-scale':",
                "  from scripts.openbind.profiling import stack16_delivery\n"
                "  stack16_delivery._reference(root)\n"
                "  if p['case']=='candidate-scale':",
                1,
            ),
        ],
    )
    plan["launcher_sha256"] = rerun.sha(launcher)
    stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def compare_reference(root, job):
    """Verify the archived runs first, then the scheduled smoke and its proofs."""
    from scripts.openbind.profiling import stack16_delivery

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    stock = normalized(plan)
    evidence, prior, heights, config, _ = stack16_delivery._reference(root)

    # stack16 verifies the original schema, including source manifests.
    def read_base(path):
        return stock if path == root / "plan.json" else read(path)

    with patch.object(stack16, "read", read_base):
        result = stack16.extract(root, job)
    folder = stack16.compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = stack16.compare_runs.run_path(folder)
    calls = read(run / "dispatch.json")
    require(
        calls == prior
        and rerun.CLIP_CALL not in calls
        and suite.check_chunks(stock, "candidate", calls, run, smoke=True)
        == [row[:5] for row in heights]
        and stack16.metrics(root, run, evidence, True)[0] == config
        and result["backward_checks"] == 12480
        and result["chunk_checks"] == result["matched_samples"] == 80
        and result["compiled_calls"] == 2560
        and not any(folder.glob("rank-*/receiver.json")),
        "Different dispatch, input heights, compiled coverage or configuration",
    )
    return dict(
        result,
        reference_jobs=[9367, 9368],
        matched_prefix_heights=80,
        additions=adds16_proof.collect(folder),
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected one job ID")
        print(
            json.dumps(compare_reference(Path.cwd(), int(sys.argv[1])), allow_nan=False)
        )
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Addition smoke failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
