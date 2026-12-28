"""Stage the original then shared-storage checkpoint panel in a fresh directory.

Run with EMPTY_DIR CAMPAIGN TIMING.json, using the anonymous output of the
campaign's staged tpf_slot_pair.extract. The local builder submits nothing.
From EMPTY_DIR use bash scripts/openbind/profiling/tpf_slot_quality.sh with
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import paired_blocks, rerun, stack_seed_audit
from scripts.openbind.profiling import tpf_slot_share_pair as training
from scripts.openbind.profiling import zip_seed_freeze_quality as checks
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = Path("scripts/openbind/profiling")
OLD = "stack_head_quality"
NEW = "tpf_slot_quality"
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
# SHA-256 of sha256sum output in NAMES order. The remaining hashes are from
# the original-then-restore dry checkout with the 9675 and 9677 guards.
PANEL = "43d894a057e46579ff5dc18b90d4644f85e70127ab0fce5ced2b31dbcf35f7d8"
GUARDS = "add6ebdf7c9b790870fd70fbe53a5235f1738533e8c097e1b67ae07aab494eb1"
PLAN = "fc0e7f05395137999d8b72c8e8bb04d7623ae2caf69d9991c5b7e6b1d79c515c"
HELPERS = "a93efcab52cdfedc8d8d201720e7942a43eb75c87c8a48cbd6db535e7ca9b86a"
READER = "82bf3b3ac553b59013c059bb7ca789d8ea19312d860fca197e5a4c1e0687720c"
RECEIVER = training.base.pair.RECEIVER


def qualification(report):
    paired_blocks._delivery_coverage(report, paired_blocks.SLOT)
    for source, expected in (
        (
            report,
            dict(
                smoke_job=9675,
                window_job=9677,
                reference_job=9310,
                crop=768,
                depth=8,
                world_size=8,
                updates=200,
                timed_updates=180,
            ),
        ),
        (
            report["comparison"],
            dict(
                matched_samples=1600,
                matched_rank_heights=1600,
                matched_replay_ranks=8,
                compiled_calls_per_run=51200,
                graphs_per_rank=1,
                lr_updates=200,
            ),
        ),
    ):
        require(
            all(
                type(source.get(k)) is int and source[k] == v
                for k, v in expected.items()
            ),
            "Expected a verified 768-token shared-storage pair",
        )
    jobs = tuple(report[k]["job"] for k in paired_blocks.SLOT)
    require(
        all(type(j) is int for j in jobs) and 9677 < jobs[0] < jobs[1],
        "Expected original then restore after the diagnostic",
    )
    return jobs


_WINDOWS = '''def windows(attempt, mode, arm):
    """Split the counters verified by pair.extract at the warmup boundary."""
    trial = mode == "restore"
    def expected(n):
        slots = 60 * n if trial else 0
        return dict(deliveries=n, restored=slots, released=slots,
                    copy_count=0, storage_rebindings=3 * slots)

    target = dict(warmup=expected(160), timed=expected(1440))
    counts = {k: dict.fromkeys(v, 0) for k, v in target.items()}
    for k, row in counts.items():
        row["deliveries"] = arm["receiver"][k]["deliveries"]
    # Original has no slot tracker. Both arms' draw streams were compared.
    if trial:
        for rank in range(8):
            rows = panel.graph.read(attempt / f"rank-{rank}/slot-counts.json")
            schedule = "".join(str(row["proof"]["recycles"]) for row in rows)
            require(hashlib.sha256(schedule.encode()).hexdigest() == SCHEDULE,
                    "Changed seed-42 schedule")
            for row in rows:
                window = counts["warmup" if row["step"] <= 220 else "timed"]
                for key in ("restored", "released", "copy_count", "storage_rebindings"):
                    window[key] += row["proof"][key]
    require(mode in ROLES and panel.zip_results.matches(counts, target),
            "Unexpected restore or background delivery counts")
    return counts


'''


def driver(text):
    window = text[text.index("def windows(") : text.index("def manifest(")]
    text = replace_once(text, window, _WINDOWS)
    for old, new in (
        ('plan["head_rank_sha256"]', 'plan["slot_rank_sha256"]'),
        (
            'plan["head_smoke_job"] == report["smoke_job"] == 9530',
            f'panel.digest(root / "plan.json") == "{PLAN}"\n'
            '        and plan["slot_diagnostics"] == [9675, 9677]\n'
            '        and (report["smoke_job"], report["window_job"]) == (9675, 9677)\n'
            "        and panel.zip_results.matches("
            'panel.graph.read(out / "timing.json"), report)',
        ),
        (
            'panel.digest(stage / pair.SMOKE / "plan.json"),',
            '*(panel.digest(stage / "profiling" / diag[1] / "plan.json")'
            " for diag in pair.DIAGNOSTICS),",
        ),
        (
            "background_delivery=True)",
            "background_delivery=True, smoke_job=9675, window_job=9677)",
        ),
        ("head_driver=", "slot_driver="),
        ("head_reader=", "slot_reader="),
    ):
        text = replace_once(text, old, new)
    return text


def launcher(text, stamp):
    # Reuse the same placement, accounting and checked readback as seed 43.
    require(
        stack_seed_audit._hash(
            [checks._ARGS, checks._READ, checks._PENDING], canonical=True
        )
        == GUARDS,
        "Changed scheduler or readback checks",
    )
    args = text[text.index("[[ $#") : text.index("action=$1")]
    text = replace_once(text, args, checks._ARGS.split("order=")[0])
    files = next(line for line in text.splitlines() if line.startswith("files=("))
    files = files[len("files=(") : -1] + " timing.json"
    read = checks._READ.replace("@FILES@", files)
    read = read.replace("    files=(", f"    tools={TOOLS}\n    files=(")
    read = read.replace("$campaign/candidate/src", "$campaign/baseline/src")
    read = read.replace("zip_freeze_quality.py", f"-m scripts.openbind.profiling.{NEW}")
    read = read.replace(
        "from zip_results", "from scripts.openbind.profiling.zip_results"
    )
    anchors = text[
        text.index("ref=$STAGE/") : text.index("sha256sum --quiet -c runner.sha256")
    ]
    read = replace_once(
        read,
        "    cmp -s runner.sha256",
        "    ref=$STAGE/profiling/repeat-T5pUsjOY\n    cmp -s runner.sha256",
    )
    read = replace_once(
        read,
        '"$proof")',
        '"$proof"; ' + anchors.split("\n", 1)[1].split(" >>")[0] + ")",
    )
    proof = 'counts = result["comparison"]'
    pins = text[text.index("348fbdb4") : text.index("b617508b")]
    for old, new in (
        (
            "\n}\nphase=placement\nidle_worker\n",
            "\n"
            + checks._PENDING
            + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi\n",
        ),
        (
            pins,
            f"{training.base.pair.OBSERVER}  {TOOLS}/tpf_slot_observer.py\n"
            f"{training.share.TIMING}  {TOOLS}/tpf_slot_timing.py\n"
            f"{HELPERS}  ../preflight/helpers\n{PLAN}  ../../plan.json\n",
        ),
        ("import hashlib, sys", "import hashlib, json, sys"),
        (
            proof,
            "raw = json.dumps(result, allow_nan=False, sort_keys=True, "
            'separators=(",",":"))\n'
            f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)\n'
            + proof,
        ),
        (
            'result["smoke_job"] != 9530',
            '(result["smoke_job"], result["window_job"]) != (9675, 9677)',
        ),
        (
            'pin(root.parents[1]/pair.SMOKE/"plan.json")',
            'pin(root/"submission/ids")\n'
            'for diag in pair.DIAGNOSTICS: pin(root.parent/diag[1]/"plan.json")',
        ),
        (
            'if result[role]["job"] != job or '
            'result[role]["coverage"][role] != 571584: sys.exit(1)',
            """c = result[role]["coverage"]
    if result[role]["job"] != job or c["restored"] != i * 96000: sys.exit(1)
    if c["storage_rebindings"] != i * 288000 or c["copy_count"] != 0: sys.exit(1)
    if i:
        if path.samefile(original): sys.exit(1)
        for rank in range(8): pin(attempt/f"rank-{rank}/slot-counts.json")
    else:
        original = path""",
        ),
        ("== 14 ]]\n", "== 24 ]]\n" + read),
        (
            "if [[ $action == check ]]; then\n    ssh",
            "if [[ $action != submit ]]; then\n    ssh",
        ),
        ('"$action" "$digest")', '"$action" "$digest" "${4:-}")'),
        ("printf '9543/9544,", "[[ $action == read ]] || printf '9543/9544,"),
    ):
        text = replace_once(text, old, new)
    return text.replace("sha256sum --quiet -c", "sha256sum --status -c").replace(
        "stack_head_quality.sbatch)", "stack_head_quality.sbatch timing.json)"
    )


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign),
        "Expected an empty directory and one campaign",
    )
    jobs = qualification(report)
    training.prior()
    stamp = stack_seed_audit._hash(report, canonical=True)
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name in NAMES:
        copyfile(rerun.HERE / name, folder / name.replace(OLD, NEW))
    manifest = "".join(
        f"{rerun.sha(folder / n.replace(OLD, NEW))}  {n}\n" for n in NAMES
    )
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == PANEL,
        "Changed checkpoint panel",
    )
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    ids = {
        "9543": str(jobs[0]),
        "9544": str(jobs[1]),
        "repeat-SW3UlWB1": campaign,
        "@CAMPAIGN@": campaign,
    }
    for name in NAMES[:3]:
        path = folder / name.replace(OLD, NEW)
        text = path.read_text()
        if name.endswith(".sh"):
            text = launcher(text, stamp)
        elif name.endswith(".py"):
            text = driver(text)
        for old, new in (
            (OLD, NEW),
            ("stack_head_pair", "tpf_slot_pair"),
            ("candidate-head-", "candidate-slot-"),
            ("stack-head-eval", "tpf-slot-eval"),
            ("head projection", "attention replay"),
            ("Head projection", "Attention replay"),
            ("projection", "attention replay"),
            ("direct", "restore"),
            (
                "dd2e1780549a1c948458f716a07608351398ac94bac219917d6a9fe078abbaac",
                READER,
            ),
            (
                "1deadc2e65460f785545891b80e2bd93d78875fb5475a2f902706b6889854c99",
                training.RANK,
            ),
            (
                "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6",
                RECEIVER,
            ),
        ):
            text = text.replace(old, new)
        path.write_text(
            re.sub(r"\b954[34]\b|repeat-SW3UlWB1|@CAMPAIGN@", lambda m: ids[m[0]], text)
        )
    subprocess.run(["bash", "-n", root / SCRIPT], check=True)
    return subprocess.check_output(
        ["bash", root / SCRIPT, "dry", campaign, "worker-0"], text=True
    ).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("campaign")
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    print(
        build(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
