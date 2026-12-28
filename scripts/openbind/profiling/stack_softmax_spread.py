"""Check concentration of the two softmax RMSD changes on archived scores.

Run on stdin in a verified evaluation folder with the matching baseline/src
on PYTHONPATH. Only grouped differences and summary statistics leave the job.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

PANELS = {
    9664: (
        "repeat-Lga1wyV4",
        (9625, 9626),
        "bbef9627b61dcc63fa7ede248181571c602c1f9f1c1246a5f4fc36d21b68df52",
        "e3c4d46bd9a1ae92c29d6ebb03e6871d5cbc26ba2755ff0e71c1220c1f484b29",
        8,
    ),
    9724: (
        "repeat-XiRepKoC",
        (9705, 9706),
        "74a537e918d4b70fe939ca0fc9a38f6ffd12ab727eba169b9c5dd62f757a3ed9",
        "40eb3df92976b35f01a0db59e30d98ef939bf6a7b3b17ea03e6f35a1e403c1fd",
        7,
    ),
}


def check(ok):
    if not ok:
        raise ValueError("Unverified RMSD comparison")


def digest(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-12, rel_tol=0))


def summarize(matrix):
    check(len(matrix) == 5 and all(len(row) == 4 for row in matrix))
    flat = [x for row in matrix for x in row]
    check(all(type(v) is float and math.isfinite(v) for v in flat))
    return dict(
        mean=fmean(flat),
        by_seed=[fmean(row) for row in matrix],
        by_target_sorted=sorted(fmean(row) for row in zip(*matrix, strict=True)),
        higher=sum(x > 0 for x in flat),
        lower=sum(x < 0 for x in flat),
        low=min(flat),
        high=max(flat),
        median=median(flat),
    )


def validate(row, result):
    job = result["quality_job"]
    check(job in PANELS and digest(result) == PANELS[job][2])
    check(
        type(row) is dict
        and row.keys()
        == {
            "quality_job",
            "mean",
            "by_seed",
            "by_target_sorted",
            "higher",
            "lower",
            "low",
            "high",
            "median",
        }
    )
    check(type(row["quality_job"]) is int and row["quality_job"] == job)
    check(all(type(row[k]) is int and 0 <= row[k] <= 20 for k in ("higher", "lower")))
    check(row["higher"] + row["lower"] <= 20)
    for k in ("low", "high", "mean", "median"):
        check(type(row[k]) is float and math.isfinite(row[k]))
    for k, n in (("by_seed", 5), ("by_target_sorted", 4)):
        values = row[k]
        check(type(values) is list and len(values) == n)
        check(
            all(
                type(v) is float and math.isfinite(v) and row["low"] <= v <= row["high"]
                for v in values
            )
        )
        close(fmean(values), row["mean"])
    check(row["by_target_sorted"] == sorted(row["by_target_sorted"]))
    check(row["low"] <= row["median"] <= row["high"])
    check(
        (row["higher"] > 0) == (row["high"] > 0)
        and (row["lower"] > 0) == (row["low"] < 0)
    )
    close(row["mean"], result["pairs"][0]["rmsd"]["delta"])
    return row


def extract(out):
    from scripts.openbind.profiling import zip_quality as panel

    job = int((out / "id").read_text())
    campaign, jobs, pin, runner, n = PANELS[job]
    check(
        Path(panel.__file__).resolve()
        == out / "scripts/openbind/profiling/zip_quality.py"
    )
    check(
        all(
            (out / p).is_file() and not (out / p).is_symlink()
            for p in ("verified", "runner.sha256", "id", "manifest.json", "result.json")
        )
    )
    head = b"".join((out / "runner.sha256").read_bytes().splitlines(True)[:n])
    check(hashlib.sha256(head).hexdigest() == runner)
    result = panel.graph.read(out / "result.json")
    record = panel.graph.read(out / "manifest.json")
    (spec,) = record["pairs"]
    check(digest(result) == pin and record["campaign"] == campaign)
    check(record["runner"] == panel.digest(panel.__file__))
    check(tuple(spec[s]["job"] for s in panel.ARMS) == jobs)
    check(spec["baseline"]["checkpoint"] != spec["candidate"]["checkpoint"])
    paths = {panel.folder(out, 1, arm, seed) for arm in panel.ARMS for seed in range(5)}
    for name in ("scores.json", "checked.json"):
        check(set(out.rglob(name)) == {p / name for p in paths})
    matrix = []
    names = None
    for seed in range(5):
        arms = []
        for side in panel.ARMS:
            path = panel.folder(out, 1, side, seed)
            receipt = panel.check(out, record, 1, side, seed)
            mark = path / "checked.json"
            check(
                not mark.is_symlink()
                and panel.zip_results.matches(
                    panel.graph.read(mark), dict(receipt, quality_job=job)
                )
            )
            rows = panel.graph.read(path / "scores.json")["targets"]
            if names is None:
                names = sorted(rows)
            check(sorted(rows) == names and len(names) == 4)
            arms.append([rows[t]["rmsd"] for t in names])
        matrix.append([b - a for a, b in zip(*arms, strict=True)])
    replay = panel.summarize(out / "round-1", 1, spec)
    (published,) = result["pairs"]
    for k in ("rmsd", "selection"):
        for a, b in (("bounded", "original"), ("decoder", "fused"), ("delta", "delta")):
            close(replay[k][a], published[k][b])
    for a, b in zip(replay["per_seed"], published["per_seed"], strict=True):
        check(a["seed"] == b["seed"])
        close(a["delta"], b["delta"])
    return validate(dict(quality_job=job, **summarize(matrix)), result)


def omissions(row):
    """Means when dropping one item, one seed or one target at a time."""

    def limits(values):
        n = len(values)
        return tuple(
            (n * row["mean"] - v) / (n - 1) for v in (max(values), min(values))
        )

    return (
        (20 * row["mean"] - row["high"]) / 19,
        limits(row["by_seed"]),
        limits(row["by_target_sorted"]),
    )


if __name__ == "__main__":
    try:
        print(json.dumps(extract(Path.cwd()), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == "<stdin>":
            tb = tb.tb_next
        sys.exit(f"RMSD receipt failed at line {tb.tb_lineno} ({type(exc).__name__})")
