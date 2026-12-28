"""Stage a scoped CPython freeze comparison on top of the clean depth-12 pair.

Both jobs deliver in the background and collect at the same 16 boundaries.
Only clean-2 freezes the surviving objects between the first and last.
"""

import json
from pathlib import Path
from statistics import fmean

if __package__:
    from scripts.openbind.profiling import zip_receive
else:
    import zip_receive

graph = zip_receive.graph
rerun = zip_receive.rerun
require = graph.require
HERE = Path(__file__).resolve().parent
TOOLS = "scripts/openbind/profiling"
ENTRY, READER = "zip_gc_clean_rank.py", "zip_receive.py"
PAIR, HELPER = "zip_freeze_pair.py", "zip_freeze_rank.py"
BASE = {
    ENTRY: rerun.GC_COUNTS,
    READER: "f95df8ca5f55070bfbeff9e76839a4f6073f1edb57b3a6cd3fb5088b9637cd64",
}
PINS = {
    ENTRY: "58cab47f5865406061c75663660dbd29709dbe26a3d9e2c951b21435e44e0bd0",
    READER: "b75fc0b7a0af5619d5da9e2d98db9d059c8c40833c3093469c7014b22c6bbbab",
    HELPER: "20e2520dd02cbf41bfd1c0da86ef0054f06c3d352d01e3a083350cfdb79fc84b",
}


def check_plan(legacy):
    require(
        legacy.pop("gc_freeze_384", None) is True
        and legacy.pop("freeze_rank_sha256", None) == PINS[HELPER]
        and legacy.pop("freeze_pair_sha256", None) == rerun.sha(Path(__file__))
        and legacy.pop("gc_counts_sha256", None) == PINS[ENTRY],
        "Expected a scheduled collection pair with scoped freezing",
    )
    return True


def check_files(tools):
    for name, pin in {**PINS, PAIR: rerun.sha(Path(__file__))}.items():
        path = tools / name
        require(
            path.is_file() and not path.is_symlink() and rerun.sha(path) == pin,
            "Changed scoped collection source",
        )


def summary(attempt, paths, frozen):
    """Require both independent counts and every boundary, including teardown."""
    from scripts.openbind.profiling import zip_freeze_rank

    extras = [p.with_name("freeze-counts.json") for p in paths]
    require(
        len(paths) == 8
        and sorted(attempt.glob("rank-*/freeze-counts.json")) == extras
        and all(p.is_file() and not p.is_symlink() for p in extras),
        "Missing collection boundary evidence",
    )
    records = []
    for rank, (path, extra) in enumerate(zip(paths, extras, strict=True)):
        record = graph.read(extra)
        require(
            zip_freeze_rank.validate(record, rank, frozen) == graph.read(path),
            "Inconsistent full-collection counts",
        )
        records.append(record["rows"])

    def cost(row):
        return (sum(row["collect_ns"]) + row["transition_ns"]) / 1e6

    return dict(
        gc_boundaries=records,
        gc_wall=dict(
            warmup_ms=fmean(cost(rows[0]) for rows in records),
            intermediate_ms=fmean(cost(r) for rows in records for r in rows[1:-1]),
            terminal_ms=fmean(cost(rows[-1]) for rows in records),
            timed_ms_per_rank_update=fmean(
                sum(cost(r) for r in rows[1:]) / 180 for rows in records
            ),
            peak_sampled_rss_bytes=max(
                r["rss_bytes"] for rows in records for r in rows
            ),
            peak_rank_rss_growth_bytes=max(
                max(r["rss_bytes"] for r in rows) - rows[0]["rss_bytes"]
                for rows in records
            ),
        ),
    )


def overlay(name, text):
    def change(old, new):
        nonlocal text
        require(text.count(old) == 1, "Unexpected scoped collection anchor")
        text = text.replace(old, new)

    if name == ENTRY:
        change(
            "    measure(\n        Path(sys.argv[1]),",
            "    from scripts.openbind.profiling import zip_freeze_rank\n"
            "    zip_freeze_rank.measure(\n        Path(sys.argv[1]),",
        )
        change(
            '        role == "candidate-receive",\n'
            "        metrics,\n        pilot_rank,",
            "        True,\n        metrics,\n        pilot_rank,\n"
            '        freeze=role == "candidate-receive",',
        )
    else:
        require(name == READER, "Unknown collection source")
        change(
            "    check_order(plan)\n",
            "    from scripts.openbind.profiling import zip_freeze_pair\n"
            "    check_order(plan)\n"
            '    require("gc_counts_sha256" in plan, "Missing collection policy")\n',
        )
        change(
            'legacy.pop("gc_counts_sha256") == rerun.GC_COUNTS',
            "zip_freeze_pair.check_plan(legacy)",
        )
        change(
            "def check_gc_files(tools, plan):",
            "def check_gc_files(tools, plan):\n"
            "    from scripts.openbind.profiling import zip_freeze_pair\n"
            "    zip_freeze_pair.check_files(tools)",
        )
        change(
            'graph.read(path), rank, key == "clean-2"', "graph.read(path), rank, True"
        )
        change(
            '    return {"gen2": ',
            "    from scripts.openbind.profiling import zip_freeze_pair\n"
            '    info = zip_freeze_pair.summary(attempt, paths, key == "clean-2")\n'
            '    return {**info, "gen2": ',
        )
        change(
            "        dict(control=sync, scheduled=receive)",
            "        dict(control=sync, scheduled=receive, gc_freeze_384=True)",
        )
    compile(text, name, "exec")
    return text


def adapt(root, plan):
    """Only modify unused private snapshots with verified helper manifests."""
    root = Path(root)
    zip_receive.validate_plan(plan)
    require(
        plan.get("gc_counts_sha256") == BASE[ENTRY]
        and not (root / "submission").exists()
        and all(
            not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        ),
        "Expected an unused scheduled comparison",
    )
    graph.sources(root, plan)
    for side in ("baseline", "candidate"):
        base = root / side
        src = base / "src"
        tools = src / TOOLS
        manifest = base / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        for name, pin in BASE.items():
            path = tools / name
            require(
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_nlink == 1
                and rerun.sha(path) == pin,
                "Expected original scheduled helper",
            )
            path.write_text(overlay(name, path.read_text()))
        for name in (PAIR, HELPER):
            with (tools / name).open("xb") as out:
                out.write((HERE / name).read_bytes())
            keys.add(f"{TOOLS}/{name}")
        check_files(tools)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    plan.update(
        gc_freeze_384=True,
        gc_counts_sha256=PINS[ENTRY],
        freeze_rank_sha256=PINS[HELPER],
        freeze_pair_sha256=rerun.sha(Path(__file__)),
    )
    check_plan(dict(plan))
    graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
