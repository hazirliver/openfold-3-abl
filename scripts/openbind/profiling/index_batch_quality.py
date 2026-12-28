"""Stage the 768 batched index panel from a verified full-precision timing pair.

Build locally with EMPTY_DIR CAMPAIGN TIMING.json. In EMPTY_DIR run bash
scripts/openbind/profiling/index_batch_quality.sh dry|check|submit CAMPAIGN WORKER
or use read CAMPAIGN zip-eval-XXXXXXXX JOB to recheck the aggregate.
Use --seed43 when staging the independent repeat with parent 9662.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_batch_pair as timing
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack_optimizer_quality as original
from scripts.openbind.profiling import tpf_tri_quality as shared
from scripts.openbind.profiling import zip_seed_freeze_quality as checks
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = Path("scripts/openbind/profiling")
OLD, NEW = "stack_optimizer_quality", "index_batch_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (
    OLD + ".sh",
    OLD + ".py",
    OLD + ".sbatch",
    "stack_receive_quality.py",
    "zip_quality.py",
    "zip_results.py",
    "zip_compare.py",
    "zip_replay.py",
)
PANEL = "bd4b537e537082963a509bc49e9002161c11f33d30ea734b1ad82d867fbde3db"
GUARDS = "add6ebdf7c9b790870fd70fbe53a5235f1738533e8c097e1b67ae07aab494eb1"
PLAN = "bc9fc4b7b3750954d5ab0548bd9f6bd76b816bbe259ec866a5d975090dcb5fb1"
SMOKE = f"profiling/{timing.UPSTREAM}/candidate/runs/compare-turbo-768-9721"


def snapshot():
    """Rebuild the two timing trees and bind the private reader and worker."""
    require(timing.prior() is not False, "Unverified batched index clock")
    with tempfile.TemporaryDirectory() as tmp:
        folder = timing.stage(Path(tmp).resolve() / "trial")
        _, dry = timing.launch(folder, "worker-0")
        plan, _ = json.JSONDecoder(
            object_pairs_hook=stack_seed_audit._unique
        ).raw_decode(dry)
        require(
            hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
            == PLAN
            and plan["stack_index_reference"] == SMOKE
            and plan["train_seed"] == 42
            and rerun.sha(folder / timing.READER) == timing.REPORT
            and rerun.sha(folder / timing.RANK) == timing.ENTRY
            and rerun.sha(folder / "verify_group_index.py") == timing.live.VERIFIER,
            "Changed batched index timing sources",
        )


def _repeat_guard(row, slot):
    """Embed the same integer counts in the standalone launcher and evaluator."""
    expected = tuple(timing.repeat_counts(i) for i in range(2))
    return (
        f"all(type({row}.get(k)) is int and {row}[k] == v "
        f"for k, v in {expected!r}[{slot}].items())"
    )


def driver(source, *, seed43=False):
    for old, new in (
        ("batched minus compiled", "indexed minus control"),
        ('("compiled", "batched")', '("control", "indexed")'),
        ("stack_optimizer_rank_sha256", "stack_index_rank_sha256"),
        (
            'and plan["turbo_runtime"] == 8399',
            f'and panel.digest(root / "plan.json") == "{PLAN}"\n'
            f'        and plan["stack_index_reference"] == pair.SMOKE == "{SMOKE}"\n'
            '        and report["smoke_job"] == 9721\n'
            "        and panel.zip_results.matches("
            'panel.graph.read(out / "timing.json"), report)\n'
            '        and plan["turbo_runtime"] == 8399',
        ),
        (
            'and arm["first_clip_calls"] == slot',
            "and " + _repeat_guard("arm", "slot")
            if seed43
            else 'and arm["first_index_calls"] == 8 * slot\n'
            '            and arm["first_batch_checks"] == 4 * slot',
        ),
        ("clip dispatch", "index dispatch"),
        ("background_delivery=True)", "background_delivery=True, smoke_job=9721)"),
        ('ENTRY = "', f'WORKER = "{timing.RANK}"\nENTRY = "'),
    ):
        source = replace_once(source, old, new)
    return source.replace("pair.ENTRY", "WORKER")


def launcher(source, stamp, *, seed43=False):
    """Check the exact reader output before any submission and on readback."""
    require(
        stack_seed_audit._hash(
            [checks._ARGS, checks._READ, checks._PENDING], canonical=True
        )
        == GUARDS,
        "Changed scheduler or readback checks",
    )
    args = source[source.index("[[ $#") : source.index("action=$1")]
    files = next(s for s in source.splitlines() if s.startswith("files=("))
    files = files[len("files=(") : -1] + " timing.json"
    read = replace_once(shared.readback(source, files), shared.NEW, NEW)
    dispatch = (
        "    if not " + _repeat_guard("result[role]", "i") + ": sys.exit(1)"
        if seed43
        else '    if result[role]["first_index_calls"] != 8*i: sys.exit(1)\n'
        '    if result[role]["first_batch_checks"] != 4*i: sys.exit(1)'
    )
    for old, new in (
        (args, checks._ARGS.split("order=")[0]),
        (
            "Compiled optimizer 9490 then batched optimizer 9491",
            "Control 9490 then batched indexing 9491",
        ),
        ("candidate-compiled", "candidate-control"),
        ("candidate-batched", "candidate-index"),
        (
            "\n}\nphase=placement\nidle_worker\n",
            "\n"
            + checks._PENDING
            + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi\n",
        ),
        (
            "43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71",
            timing.live.CORE,
        ),
        (
            f"{timing.FILES[timing.READER]}  {TOOLS}/{timing.READER}",
            f"{timing.live.VERIFIER}  {TOOLS}/verify_group_index.py\n"
            f"{timing.HELPERS}  ../preflight/helpers\n{PLAN}  ../../plan.json",
        ),
        ("import hashlib, sys", "import hashlib, json, sys"),
        (
            'counts = result["comparison"]',
            "raw = json.dumps(result, sort_keys=True, allow_nan=False, "
            'separators=(",",":"))\n'
            f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)\n'
            f'if pair.SMOKE != "{SMOKE}" or result["smoke_job"] != 9721: sys.exit(1)\n'
            'counts = result["comparison"]',
        ),
        ('pin(root/"plan.json")', 'pin(root/"plan.json")\npin(root/"submission/ids")'),
        (
            '(("compiled",9490), ("batched",9491))',
            '(("control",9490), ("indexed",9491))',
        ),
        (
            '    if result[role]["job"] != job or '
            'result[role]["first_clip_calls"] != i: sys.exit(1)',
            f"""    if i:
        if path.samefile(control): sys.exit(1)
    else:
        control = path
    if result[role]["job"] != job: sys.exit(1)
{dispatch}
    if result[role]["receiver"]["warmup"]["deliveries"] != 160: sys.exit(1)""",
        ),
        (
            '    pin(attempt/"tools"/pair.ENTRY)',
            f'    worker = attempt/"tools"/"{timing.RANK}"\n'
            "    pin(worker)\n"
            "    if hashlib.sha256(worker.read_bytes()).hexdigest() != pair.RANK:\n"
            "        sys.exit(1)\n"
            '    script = (attempt/"job").read_text()\n'
            f'    if script.count("exec python {TOOLS}/{timing.RANK}") != 1:\n'
            "        sys.exit(1)\n"
            '    if "exec python scripts/openbind/pilot_rank.py" in script:\n'
            "        sys.exit(1)",
        ),
        ("== 7 ]]\n", "== 8 ]]\n" + read),
        (
            "if [[ $action == check ]]; then\n    ssh",
            "if [[ $action != submit ]]; then\n    ssh",
        ),
        ('"$action" "$digest")', '"$action" "$digest" "${4:-}")'),
        ("printf '9490/9491,", "[[ $action == read ]] || printf '9490/9491,"),
    ):
        source = replace_once(source, old, new)
    return source.replace("sha256sum --quiet -c", "sha256sum --status -c").replace(
        OLD + ".sbatch)", OLD + ".sbatch timing.json)"
    )


def _repeat_pins():
    """Bind both evaluator trees to the independently audited timing snapshot."""
    from scripts.openbind.profiling import index_batch_seed as seed

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = seed.build(root)
        tools = root / "baseline/src" / TOOLS
        require(
            plan["manifests"]["baseline/helpers"]
            == plan["manifests"]["candidate/helpers"]
            and rerun.sha(tools / "receiver_pair.py") == timing.RECEIVER,
            "Unmatched timing helpers",
        )
        return {
            PLAN: rerun.sha(root / "plan.json"),
            timing.REPORT: rerun.sha(tools / seed.READER),
            timing.ENTRY: rerun.sha(tools / timing.RANK),
            timing.HELPERS: plan["manifests"]["baseline/helpers"],
            "parent-cueq-384-8051": f"parent-cueq-384-{plan['parent_job']}",
            timing.READER: seed.READER,
            "stack_index_pair as pair": "stack_index_seed_pair as pair",
            "pair.SMOKE": "pair.original.SMOKE",
            "pair.SIDES": "pair.original.SIDES",
        }


def _repeat_source(source, pins, name, first):
    for old, new in pins.items():
        # The shell pins the full helper manifest and checks the parent
        # during both submission and readback.
        if old == timing.HELPERS and name.endswith(".py"):
            continue
        expected = 2 if name.endswith(".sh") and old == "parent-cueq-384-8051" else 1
        require(source.count(old) == expected, "Changed repeat panel template")
        source = source.replace(old, new)
    if name.endswith(".sh"):
        return replace_once(
            source,
            'result["reference_job"] != 9310',
            f'result["reference_job"] != {first} '
            'or result["dispatch_reference"] != 9310',
        )
    source = replace_once(
        source,
        'report["reference_job"] == 9310',
        'report["reference_job"] == JOBS[0]\n'
        '        and report["dispatch_reference"] == 9310\n'
        '        and report["train_seed"] == 43',
    )
    # The shared export function supplies the first schedule's header. Copy
    # provenance only from the timing record checked by manifest() on export.
    return replace_once(
        source,
        "            result = shared.export(out)",
        """            result = shared.export(out)
            (timing,) = record["training"]
            for field in ("reference_job", "train_seed", "dispatch_reference",
                          "parent_job", "audit_job", "audit384_job"):
                result[field] = timing[field]""",
    )


def stage(root, campaign, report, *, seed43=False):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and campaign
        not in (timing.UPSTREAM, Path(rerun.PHASE_PROBE_REFERENCE).parts[1]),
        "Expected an empty directory and a new timing campaign",
    )
    jobs = tuple(report[role]["job"] for role in ("control", "indexed"))
    stamp = stack_seed_audit._hash(report, canonical=True)
    require(
        stack_seed_audit._hash(
            timing.validate(report, jobs, seed43=seed43), canonical=True
        )
        == stamp,
        "Changed timing report",
    )
    sources = {n: stack_seed_audit._file(rerun.HERE / n).read_bytes() for n in NAMES}
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {n}\n" for n, data in sources.items()
    )
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == PANEL,
        "Changed checkpoint panel",
    )
    if seed43:
        pins = _repeat_pins()
    else:
        snapshot()
    ids = {
        "9490": str(jobs[0]),
        "9491": str(jobs[1]),
        original.CAMPAIGN: campaign,
        "@CAMPAIGN@": campaign,
    }
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name, data in sources.items():
        path = folder / name.replace(OLD, NEW)
        if name not in NAMES[:3]:
            path.write_bytes(data)
            continue
        source = data.decode()
        if name.endswith(".sh"):
            source = launcher(source, stamp, seed43=seed43)
        elif name.endswith(".py"):
            source = driver(source, seed43=seed43)
        for old, new in (
            (original.READER, timing.REPORT),
            (original.ENTRY, timing.ENTRY),
            ("stack_optimizer_pair", "stack_index_pair"),
            (OLD, NEW),
            ("stack-optimizer-eval", "index-batch-eval"),
            ("Optimizer", "Index"),
            ("optimizer", "index"),
        ):
            source = source.replace(old, new)
        if seed43 and name.endswith((".sh", ".py")):
            source = _repeat_source(source, pins, name, jobs[0])
        path.write_text(
            re.sub(
                r"\b949[01]\b|repeat-0RKtUDZe|@CAMPAIGN@", lambda m: ids[m[0]], source
            )
        )
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    files = [TOOLS / n.replace(OLD, NEW) for n in (NAMES[1], *NAMES[3:], NAMES[2])]
    rows = "".join(
        f"{rerun.sha(root / p)}  {p}\n" for p in (*files, Path("timing.json"))
    )
    digest = hashlib.sha256(rows.encode()).hexdigest()
    script = root / SCRIPT
    marker = "remote=$(cat <<'REMOTE'"
    script.write_text(
        replace_once(
            script.read_text(), marker, f"[[ $digest == {digest} ]]\n" + marker
        )
    )
    subprocess.run(["bash", "-n", script], check=True)
    return subprocess.check_output(
        ["bash", script, "dry", campaign, "worker-0"], text=True
    ).strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed43", action="store_true")
    cli.add_argument("directory", type=Path)
    cli.add_argument("campaign")
    cli.add_argument("timing", type=Path)
    args = cli.parse_args()
    print(
        stage(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
            seed43=args.seed43,
        )
    )
