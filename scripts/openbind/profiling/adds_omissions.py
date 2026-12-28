"""Recheck archived fusion results with each evaluation case left out.

Stream to stdin in a verified evaluation directory for a single job. Only
anonymous sorted differences and coverage counts leave the directory.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean

# File stem, training campaign, jobs, canonical local result, staged runner list.
PANELS = {
    9572: (
        "stack-adds",
        "repeat-YYSOKNYM",
        (9518, 9519),
        "ca1f53ce5ae34772474ca9a64c0161a96dbf371c3d495fd52f91cc426056625f",
        "c4048c847d162e2d7475ec67febcdfa46d98f98ccf982a7979e3f4eb4a489be6",
    ),
    9624: (
        "stack-loop-adds",
        "repeat-AoONs8T5",
        (9588, 9589),
        "8f14614126c1feb6e1562dc96deaa68ce18bd1bc1eafc513e7b242c530b91a5a",
        "b7e43dda71a1d329090480fa44c7b76920ea6e969796e525a960bbd6d4a3f488",
    ),
    9704: (
        "stack-seed43-adds",
        "repeat-BBLh4u6F",
        (9669, 9670),
        "141b4d3468298b1809ba95ebac6bbece89ae97943d1b8ce8e0d93e735d05e6c8",
        "eefbaab8902b54470a667cbce775935b22e1af4766fb684268c76d9d853e311f",
    ),
    9952: (
        "stack-seed43-plain-adds",
        "repeat-HVoggdRJ",
        (9939, 9940),
        "a02bd8eeb24224043192a6da48df6d82cf12d6531e4477e309b7af4fce89d84a",
        "45fa63bd25cc63afb9b5e37c9996590294caa178cb1e6462828e3d147a3e37d5",
    ),
    9982: (
        "stack16-adds",
        "repeat-tXQccV6O",
        (9955, 9954),
        "a4acbbf08588639eafdcbc4970dc0799a2a58f6f9a59393c5fc87b42b70ce230",
        "86d50bd493de10314b222f209002d4e990ceaeaf18d182f0fdfa68d386225995",
    ),
}
RECEIPT = "8400eb01c3356ce5e1c4d9a17e230aa5dcfcf2abdee408faa36b54b327b912e5"


def check(ok):
    if not ok:
        raise ValueError("Unverified omission calculation")


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-12, rel_tol=0))


def score(rows, weights, keep):
    """Match suite.quality, averaging each metric over its own support."""
    check(rows and keep and len(keep) == len(set(keep)))

    def means(key):
        eligible = [t for t in keep if key in rows[0][t]]
        return [fmean(r[t][key] for r in rows) for t in eligible]

    values = {k: v for k in weights if (v := means(k))}
    check(values and all(math.isfinite(weights[k]) and weights[k] >= 0 for k in values))
    active = [weights[k] for k in values]
    check(sum(active) > 0)
    selection = fmean([fmean(v) for v in values.values()], weights=active)
    rmsd = means("rmsd")
    check(len(rmsd) == len(keep) and math.isfinite(selection))
    return selection, fmean(rmsd), len(values)


def summarize(arms, weights, published):
    check(set(arms) == {"original", "fused"})
    first = arms["original"][0]
    names = sorted(first)
    check(len(names) == 4)
    for rows in arms.values():
        check(len(rows) == 5)
        for row in rows:
            check(
                row.keys() == first.keys()
                and all(row[t].keys() == first[t].keys() for t in names)
            )
            check(
                all(
                    type(v) is float and math.isfinite(v)
                    for obj in row.values()
                    for v in obj.values()
                )
            )
    check(len(published["per_seed"]) == 5)
    for i, p in enumerate(published["per_seed"]):
        check(i == p["seed"])
        for arm in arms:
            close(score([arms[arm][i]], weights, names)[0], p[arm])
        close(p["fused"] - p["original"], p["delta"])

    def compare(keep, active):
        a, b = (score(arms[k], active, keep) for k in ("original", "fused"))
        check(a[2] == b[2])
        if len(keep) == 4 and active == weights:
            for i, k in enumerate(("selection", "rmsd")):
                close(a[i], published[k]["original"])
                close(b[i], published[k]["fused"])
                close(b[i] - a[i], published[k]["delta"])
        return b[0] - a[0], b[1] - a[1], a[2]

    _, _, metrics = compare(names, weights)
    omissions = []
    for drop in names:
        keep = [t for t in names if t != drop]
        selection, rmsd, n = compare(keep, weights)
        active = {k: w for k, w in weights.items() if any(k in first[t] for t in keep)}
        restricted, _, count = compare(names, active)
        # Change the set of eligible metrics first, then the cases.
        check(count == n)
        omissions.append((selection, rmsd, n, restricted, selection - restricted))
    selection, rmsd, n, restricted, effect = map(sorted, zip(*omissions, strict=True))
    close(fmean(selection), fmean(restricted) + fmean(effect))
    close(fmean(rmsd), published["rmsd"]["delta"])
    return dict(
        selection=selection,
        rmsd=rmsd,
        metrics=metrics,
        remaining=n,
        restricted=restricted,
        case_effect=effect,
    )


def extract(out, job):
    from scripts.openbind.profiling import zip_quality as panel

    _, campaign, jobs, pin, runner = PANELS[job]
    check(
        Path(panel.__file__).resolve()
        == out / "scripts/openbind/profiling/zip_quality.py"
    )
    for name in ("verified", "runner.sha256", "id", "manifest.json", "result.json"):
        path = out / name
        check(path.is_file() and not path.is_symlink())
    check(int((out / "id").read_text()) == job)
    check(hashlib.sha256((out / "runner.sha256").read_bytes()).hexdigest() == runner)
    record = panel.graph.read(out / "manifest.json")
    result = panel.graph.read(out / "result.json")
    check(
        record["campaign"] == campaign
        and record["runner"] == panel.digest(panel.__file__)
    )
    check(digest(result) == pin and result["quality_job"] == job)
    (pair,) = record["pairs"]
    (published,) = result["pairs"]
    arm_keys = {"baseline": "original", "candidate": "fused"}
    check(tuple(pair[k]["job"] for k in arm_keys) == jobs)
    check(pair["baseline"]["checkpoint"] != pair["candidate"]["checkpoint"])
    expected = {panel.folder(out, 1, k, s) for k in arm_keys for s in range(5)}
    for filename in ("scores.json", "checked.json"):
        check(set(out.rglob(filename)) == {p / filename for p in expected})
    arms = {}
    weights = None
    for side, arm in arm_keys.items():
        arms[arm] = []
        for seed in range(5):
            path = panel.folder(out, 1, side, seed)
            receipt = panel.check(out, record, 1, side, seed)
            mark = path / "checked.json"
            check(
                not mark.is_symlink()
                and panel.zip_results.matches(
                    panel.graph.read(mark), dict(receipt, quality_job=job)
                )
            )
            raw = panel.graph.read(path / "scores.json")
            if weights is None:
                weights = raw["weights"]
            check(weights == raw["weights"])
            arms[arm].append(raw["targets"])
    return dict(quality_job=job, **summarize(arms, weights, published))


def report(root):
    rows = json.loads((root / "adds-omissions.json").read_text())
    check(digest(rows) == RECEIPT)
    check([r["quality_job"] for r in rows] == list(PANELS))
    lines = [
        "# Does the fusion comparison depend on the four evaluation cases?",
        "",
        "With the standard optimizer, all three comparisons had lower selection "
        "with fusion. Each changes sign in one of the four omissions. Only the "
        "16-GPU comparison retains lower RMSD after every omission. Keep fusion "
        "optional pending broader checks.",
        "",
        "Each row compares two step-400 checkpoints on the same draws. Values "
        "are fused minus original. Higher selection and lower RMSD are favorable. "
        "The ranges cover four ways to keep three cases, with all five evaluation "
        "seeds in every case. These are sensitivity checks on the same checkpoints.",
        "",
        "| Evaluation | GPUs | Optimizer | Training seed | Selection | "
        "Three cases | RMSD | Three cases |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        job = row["quality_job"]
        name, _, jobs, pin, _ = PANELS[job]
        path = root / f"{name}-768-quality.json"
        result = json.loads(path.read_text())
        check(digest(result) == pin)
        (pair,) = result["pairs"]
        check(jobs == (pair["original_job"], pair["fused_job"]))
        check(row["metrics"] == 6 and row["remaining"] == [4, 4, 5, 5])
        check(row["case_effect"] == [0.0] * 4 and row["restricted"] == row["selection"])
        close(fmean(row["rmsd"]), pair["rmsd"]["delta"])
        opt = "Batched" if job in (9624, 9704) else "Standard"
        line = (
            f"| [{job}]({path.name}) | {result['world_size']} | "
            f"{opt} | {result['train_seed']} |"
        )
        for key in ("selection", "rmsd"):
            vals = row[key]
            check(
                len(vals) == 4
                and sorted(vals) == vals
                and all(math.isfinite(x) for x in vals)
            )
            line += f" {pair[key]['delta']:+.6f} | {vals[0]:+.6f} to {vals[-1]:+.6f} |"
        lines.append(line)
    lines.extend(
        [
            "",
            "## Why the selection sign changes",
            "",
            "Each omission leaves four or five of the six eligible metrics. "
            "First keep all four cases and restrict the weighted score to the metrics "
            "that survive the omission. Then drop the case and recompute each metric "
            "over its remaining observations. The first step reproduced all 20 "
            "selection differences exactly. The second step changed none. "
            "The sign changes therefore reflect which metrics the panel supports. "
            "RMSD covers every case.",
            "",
            "For the two-node run, [dropping one evaluation seed]"
            "(stack16-adds-768-transfer.md) retained a negative selection "
            "difference. Repeating the same four cases with more seeds cannot "
            "address their limited metric coverage.",
            "",
            "[Anonymous, independently sorted differences](adds-omissions.json) · "
            "[Reader and report]"
            "(../../../../scripts/openbind/profiling/adds_omissions.py)",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(
            report(
                Path(__file__).resolve().parents[3]
                / "docs/research/profiling/hopper-20261225"
            )
        )
        sys.exit(0)
    try:
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == "<stdin>":
            tb = tb.tb_next
        sys.exit(f"Omission failed at line {tb.tb_lineno} ({type(exc).__name__})")
