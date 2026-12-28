"""Local rehearsal for batched indexing on both retained depth-12 readers.

The original scheduled suffix pair must pass all its gates before editing
the private copy. Keep the retained model on both sides and change only
permutation_alignment.py on the trial. No timing callbacks or extra calls.
"""

import argparse
import inspect
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from textwrap import indent

from scripts.openbind.profiling import index_batch_live as batch
from scripts.openbind.profiling import rerun, verify_index_batch, zip_suffix
from scripts.openbind.profiling import zip_reuse_pair as reuse
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

SOURCE = rerun.EXPERIMENTS["group-index"]
FILES = [verify_index_batch._SHA, batch.TARGET]
PATCH = "ac4651b9ba609da120833e8a8b4221796f9d09eb02688914f3b6b2b047a750f4"
CORE = "e52c48b452e764fc5086e82869a2b28a97356e4977c5bf7642847d887efda5fe"
PRIOR = "afc1d32265bd03ad006a3303ca0969ab42b98b9d0f848db3a3b9e0af5c12d36b"
PLAN = "7d713e8f9730653d1ddaf7b3edfc755190c2c2dd4b1cd0988e4480737ba619d5"
HELPERS = "fcd24ea3639382367c52c23263ed63d24e8b2903cf9aee5dd01442dcda6c128d"


def observe(attempt, rank, tools):
    """Inlined in the rank entry. The native decoder role is always candidate."""
    from importlib import import_module
    from unittest.mock import patch

    from scripts.openbind import dispatch
    from scripts.openbind.profiling import zip_suffix

    side = attempt.parent.name
    trial = side == "candidate"
    check = zip_suffix.require
    check(
        side in zip_suffix.SIDES
        and tools == attempt.parent / "src/scripts/openbind/profiling"
        and Path(dispatch.__file__).resolve() == tools.parent / "dispatch.py"
        and zip_suffix.rerun.sha(Path(dispatch.__file__)) == zip_suffix.DISPATCH_SHA,
        "Unexpected staged backend or dispatch source",
    )

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            call = zip_suffix.rerun.INDEX_CALL
            module, name = call.split(":")
            source = import_module(module)
            target = "_checked_index_batch"
            check(
                trainer.global_step == 200
                and trainer.world_size == 8
                and trainer.global_rank == trainer.local_rank == rank
                and trainer.is_global_zero == (rank == 0)
                and Path(source.__file__).resolve()
                == attempt.parent / "src" / zip_suffix.SOURCE
                and zip_suffix.rerun.sha(Path(source.__file__))
                == zip_suffix.FILES[zip_suffix.SIDES.index(side)]
                and hasattr(source, name) == trial
                and hasattr(source, target) == trial,
                "Unexpected indexing implementation or rank",
            )
            if trial and trainer.is_global_zero:
                self._instrument(source, name, call)
                self.expected.extend([call, target])
                original = getattr(source, target)

                def counted(*args, **kwargs):
                    accepted = original(*args, **kwargs)
                    check(accepted is True, "First draw used fallback")
                    self.record(target)
                    return accepted

                # DispatchCounts removes both hooks at the end of the first draw.
                self.stack.enter_context(patch.object(source, target, counted))

    return patch.object(dispatch, "DispatchCounts", Counts)


def _rank(path):
    body = path.read_text()
    start = body.index("        zip_gc_clean_rank.measure(")
    call = body[start : body.index("\n\n    zip_suffix_rank.run(", start)]
    replace(
        path,
        reuse.ORIGINAL[reuse.RANK],
        [
            ("def run(", inspect.getsource(observe) + "\n\ndef run(", 1),
            (
                call,
                "        with observe(attempt, rank, tools):\n" + indent(call, "    "),
                1,
            ),
        ],
    )
    return rerun.sha(path)


def _reader(path, rank_pin):
    body = path.read_text()
    constants = body[body.index("SOURCE = rerun.") : body.index("DISPATCH_SHA = ")]
    replace(
        path,
        reuse.ORIGINAL[reuse.READER],
        [
            (
                constants,
                f"SOURCE, FILES, PATCH, CORE = {SOURCE!r}, {FILES!r}, "
                f"{PATCH!r}, {CORE!r}\n",
                1,
            ),
            ('"suffix_pair_384"', '"retained_index_384"', 2),
            (
                'and plan.get("experiment") == "zip-wide-12"',
                f"""and receiver and "suffix_gc_sha256" in plan
        and plan.get("experiment") == "zip-wide-12"
        and plan.get("launcher_sha256") == {reuse.ORIGINAL[reuse.RUN]!r}""",
                1,
            ),
            (
                'and plan["manifests"].get("candidate/core") == CORE,',
                f"""and plan["manifests"].get("candidate/core") == CORE
        and plan["manifests"].get("baseline/core") == {zip_suffix.CORE!r},""",
                1,
            ),
            (
                '"candidate/core": graph.CORE["candidate"]',
                '"baseline/core": graph.CORE["candidate"], '
                '"candidate/core": graph.CORE["candidate"]',
                1,
            ),
            ("rerun.ZIP_SUFFIX_GC_RANK_SHA256", repr(rank_pin), 1),
            (
                "rerun.sha(src / SOURCE) == digest",
                "rerun.sha(src / SOURCE) == digest\n"
                f"            and rerun.sha(src / {zip_suffix.SOURCE!r}) "
                f"== {zip_suffix.FILES[1]!r}",
                1,
            ),
            ('retained = 16 if side == "candidate" else 0', "retained = 16", 1),
            (
                "and calls == common | expected,",
                """and calls == common | expected | (
            {rerun.INDEX_CALL: 8, "_checked_index_batch": 4}
            if side == "candidate" else {}
        ),""",
                1,
            ),
            (
                "return {k: v for k, v in calls.items() if k not in expected}",
                "return common | expected",
                1,
            ),
            (
                'suite.check_suffix(log, 8 if side == "candidate" else 0)',
                "suite.check_suffix(log, 8)",
                1,
            ),
            (
                'retained_blocks=16 if side == "candidate" else 0,',
                """retained_blocks=16,
        first_index_calls=calls.get(rerun.INDEX_CALL, 0),
        first_batch_checks=calls.get("_checked_index_batch", 0),""",
                1,
            ),
            (
                "dict(suffix_smoke_job=9034)",
                "dict(suffix_smoke_job=9034, retained_index_384=True)",
                1,
            ),
        ],
    )


def _manifest(src, name):
    path = src.parent / "preflight" / name
    keys = [row.split("  ", 1)[1] for row in path.read_text().splitlines()]
    rerun.manifest(path, {k: rerun.sha(src / k) for k in keys})
    return rerun.sha(path)


def adapt(root, plan):
    """Apply the single difference after validating the original private pair."""
    require(
        not (root / "submission").exists()
        and plan.get("suffix_gc_sha256") == reuse.ORIGINAL[reuse.RANK]
        and plan.get("launcher_sha256") == reuse.ORIGINAL[reuse.RUN]
        and plan["manifests"]["candidate/helpers"] == PRIOR
    )
    zip_suffix.stage(root, plan)
    sides = zip_suffix.SIDES
    a, b = (root / side / "src" for side in sides)
    patch = rerun.HERE / batch.probe.NEW
    delta = root / "candidate.patch"
    for path in (
        a / zip_suffix.SOURCE,
        b / SOURCE,
        delta,
        root / "plan.json",
        *(s.parent / "preflight" / m for s in (a, b) for m in ("core", "helpers")),
    ):
        require(path.resolve(strict=True) == path and path.stat().st_nlink == 1)
    require(rerun.sha(patch) == batch.BATCH and patch.resolve(strict=True) == patch)
    shutil.copyfile(b / zip_suffix.SOURCE, a / zip_suffix.SOURCE)
    subprocess.run(["git", "apply", str(patch)], cwd=b, check=True)
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--no-index",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "baseline/src/openfold3",
            "candidate/src/openfold3",
        ],
        cwd=root,
        stdout=subprocess.PIPE,
    )
    require(diff.returncode == 1)
    delta.write_bytes(diff.stdout)
    require(rerun.sha(delta) == PATCH)
    del plan["suffix_pair_384"]
    plan.update(retained_index_384=True, changes={SOURCE: FILES}, patch_sha256=PATCH)
    pins = plan["manifests"]
    for side, src, core, sha in zip(
        sides, (a, b), (zip_suffix.CORE, CORE), FILES, strict=True
    ):
        tools = src / reuse.TOOLS
        rank = _rank(tools / reuse.RANK)
        _reader(tools / reuse.READER, rank)
        pins[f"{side}/helpers"] = _manifest(src, "helpers")
        pins[f"{side}/core"] = _manifest(src, "core")
        require(pins[f"{side}/core"] == core and rerun.sha(src / SOURCE) == sha)
        plan["suffix_gc_sha256"] = rank
    require(pins["baseline/helpers"] == pins["candidate/helpers"] == HELPERS)
    zip_suffix.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    require(rerun.sha(root / "plan.json") == PLAN)
    return plan


def prepare(root):
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_suffix_pair=True,
        zip_suffix_receiver=True,
        zip_suffix_gc=True,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    return adapt(root, plan)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = prepare(root)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, stdout=subprocess.PIPE
        )
        print("Local rehearsal only. Stock then batched indexing, both retained.")
        print(PLAN, HELPERS)
