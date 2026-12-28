"""Prepare the matched EMA panel for the 768-token attention bias pair.

Run locally with EMPTY_DIR CAMPAIGN TIMING.json. Supply the unrounded report
from the training campaign's staged bias_norm_pair module. From EMPTY_DIR,
use bash scripts/openbind/profiling/bias_norm_quality.sh with dry|check|submit
CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import bias_norm_pair_prepare as training
from scripts.openbind.profiling import paired_blocks, rerun, stack_seed_audit
from scripts.openbind.profiling import tpf_slot_share_quality as panel
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = panel.TOOLS
NEW = "bias_norm_quality"
SCRIPT = TOOLS / (NEW + ".sh")
# Hash the existing builder and all eight evaluator inputs. The four
# training pins come from the disposable mixed normalization checkout.
BUILDER = "4529eb71b404929a5db752c6d29cc1c3215e714f7fff80867868b72314b3668a"
PLAN = "02f6b45490ed5127a3ae9aea3117c474f132a1f727db197405be30dc755f94bf"
HELPERS = "188468cafaee8ced0974bb7f1ea9a417ea7a6492f33850e78e0a3956cfd7fb08"
READER = "b31f89a875bedf7ac5913b1205265e51744f6dddb7e68cb028c6054eac9c6225"
RANK = "370d1f8a45c3961213adca0d74d879729e0a3eaee80a774757e55fe04864a337"


def qualification(report):
    """Require the exact seed-42 routes, delivery, matched work and raw cadence."""
    paired_blocks._delivery_coverage(report, paired_blocks.HEAD)
    comparison = report["comparison"]
    original, direct = report["original"], report["direct"]
    jobs = original["job"], direct["job"]

    def counts(row, **fields):
        return all(type(row.get(k)) is int and row[k] == v for k, v in fields.items())

    def positive(v):
        return type(v) in (int, float) and math.isfinite(v) and v > 0

    require(
        counts(
            report,
            smoke_job=9696,
            reference_job=9310,
            crop=768,
            depth=8,
            world_size=8,
            updates=200,
            timed_updates=180,
        )
        and counts(
            comparison,
            matched_samples=1600,
            matched_rank_heights=1600,
            matched_replay_ranks=8,
            compiled_calls_per_run=51200,
            graphs_per_rank=1,
            lr_updates=200,
        )
        and all(type(n) is int for n in jobs)
        and 9696 < jobs[0] < jobs[1]
        and original["timed_valid_tokens"] == direct["timed_valid_tokens"],
        "Expected the verified compiled bias pair after the 9696 replay",
    )
    for arm in (original, direct):
        tokens = arm["timed_valid_tokens"]
        require(
            type(tokens) is int
            and 0 < tokens <= 768 * 1440
            and counts(arm["receiver"]["warmup"], deliveries=160)
            and counts(arm["receiver"]["timed"], deliveries=1440)
            and counts(arm["checkpoint"], step=400, model_entries=4890, adam_slots=4147)
            and all(
                positive(arm[k])
                for k in (
                    "timed_seconds",
                    "seconds_per_update",
                    "all_updates_seconds",
                    "valid_tokens_per_second",
                    "p95_max_rank_seconds",
                )
            )
            and arm["seconds_per_update"] == arm["timed_seconds"] / 180
            and arm["valid_tokens_per_second"] == tokens / arm["timed_seconds"],
            "Changed checkpoint, token count, delivery or timing",
        )
    speedup = original["timed_seconds"] / direct["timed_seconds"]
    expected = dict(
        speedup=speedup,
        throughput_pct=100 * (speedup - 1),
        seconds_saved_per_update=original["seconds_per_update"]
        - direct["seconds_per_update"],
        p95_saved_s=original["p95_max_rank_seconds"] - direct["p95_max_rank_seconds"],
        all_updates_saved_s=original["all_updates_seconds"]
        - direct["all_updates_seconds"],
    )
    require(
        all(
            type(comparison.get(k)) in (float, int) and comparison[k] == v
            for k, v in expected.items()
        ),
        "Timing comparison differs from the two runs",
    )
    return jobs


def driver(text):
    """Keep the original rank schedule checks with the 48-site counter schema."""
    expected = text[
        text.index("        original = 104") : text.index("    target = dict(warmup=")
    ]
    counters = """        return dict(
            recycles=8 * recycles,
            no_grad=48 * 8 * recycles,
            forward=48 * draws,
            recompute=48 * draws,
            backward=48 * draws,
            original=48 * passes if mode == "original" else 0,
            direct=48 * passes if mode == "direct" else 0,
        )

"""
    for old, new in (
        (expected, counters),
        ("head-counts.json", "norm-counts.json"),
        ('plan["head_rank_sha256"]', 'plan["norm_rank_sha256"]'),
        (
            'plan["head_smoke_job"] == report["smoke_job"] == 9530',
            f'panel.digest(root / "plan.json") == "{PLAN}"\n'
            '        and plan["norm_smoke_job"] == report["smoke_job"] == 9696\n'
            '        and plan["norm_timing_sha256"] == pair.TIMING\n'
            "        and panel.zip_results.matches("
            'panel.graph.read(out / "timing.json"), report)',
        ),
        (
            'panel.digest(stage / pair.SMOKE / "plan.json"),',
            'panel.digest(stage / "profiling" / pair.DIAGNOSTICS[0][1] / "plan.json"),',
        ),
        (
            "background_delivery=True)",
            "background_delivery=True, screen_job=9694, smoke_job=9696)",
        ),
        ("head_driver=", "norm_driver="),
        ("head_reader=", "norm_reader="),
    ):
        text = replace_once(text, old, new)
    return text


def launcher(text, stamp):
    """Reuse the bounded scheduler and readback and pin all sixteen route files."""
    text = panel.launcher(text, stamp)
    source = text[
        text.index(panel.training.base.pair.OBSERVER) : text.index("b617508b")
    ]
    coverage = text[
        text.index('    c = result[role]["coverage"]') : text.index(
            '    if result[role]["receiver"]'
        )
    ]
    route = """    c = result[role]["coverage"]
    if result[role]["job"] != job or c[role] != 263808: sys.exit(1)
    if c["backward"] != 76800 or c["no_grad"] != 110208: sys.exit(1)
    if i:
        if path.samefile(original): sys.exit(1)
    else:
        original = path
    for rank in range(8): pin(attempt/f"rank-{rank}/norm-counts.json")
"""
    for old, new in (
        (
            source,
            f"{training.TIMING}  {TOOLS}/bias_norm_timing.py\n"
            f"{HELPERS}  ../preflight/helpers\n{PLAN}  ../../plan.json\n",
        ),
        (
            '(result["smoke_job"], result["window_job"]) != (9675, 9677)',
            'result["smoke_job"] != 9696',
        ),
        (coverage, route),
        ("== 24 ]]", "== 31 ]]"),
        (f"profiling.{panel.NEW} export", f"profiling.{NEW} export"),
    ):
        text = replace_once(text, old, new)
    return text


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and rerun.sha(Path(panel.__file__)) == BUILDER,
        "Expected the original evaluator builder, empty directory and one campaign",
    )
    jobs = qualification(report)
    training.prior()
    stamp = stack_seed_audit._hash(report, canonical=True)
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name in panel.NAMES:
        copyfile(rerun.HERE / name, folder / name.replace(panel.OLD, NEW))
    manifest = "".join(
        f"{rerun.sha(folder / name.replace(panel.OLD, NEW))}  {name}\n"
        for name in panel.NAMES
    )
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == panel.PANEL,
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
    for name in panel.NAMES[:3]:
        path = folder / name.replace(panel.OLD, NEW)
        text = path.read_text()
        if name.endswith(".sh"):
            text = launcher(text, stamp)
        elif name.endswith(".py"):
            text = driver(text)
        for old, new in (
            (panel.OLD, NEW),
            ("stack_head_pair", "bias_norm_pair"),
            ("candidate-head-", "candidate-norm-"),
            ("stack-head-eval", "bias-norm-eval"),
            ("head projection", "bias normalization"),
            ("Head projection", "Bias normalization"),
            ("projection", "bias normalization"),
            (training.HEAD, READER),
            (training.RANK, RANK),
            (
                "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6",
                training.RECEIVER,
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
