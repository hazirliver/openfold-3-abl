"""Build the offline OpenFold3 experiment index from a dedicated results tree."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import fmean
from urllib.parse import quote, unquote

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import (
    extend_seeds,
    hopper_report,
    observations,
    raw_profiles,
    suite,
    training,
)

MARKER = "<!doctype html><!-- OpenFold3 experiment dashboard -->"


def replay(plan):
    args = ["python3", "scripts/openbind/profiling/rerun.py"]

    def flag(key, value):
        if value is not None:
            args.extend(["--" + key.replace("_", "-"), str(value)])

    flag("base", plan["reference"])
    for key in (
        "crop",
        "experiment",
        "shared_prefetch",
        "pairs",
        "candidate_backend",
        "turbo_runtime",
        "per_node",
        "train_seed",
        "parent_job",
        "audit_job",
    ):
        flag(key, plan.get(key))
    flag("seeds", len(plan["seeds"]))
    if plan.get("name") or (plan.get("jobs") and plan["jobs"][0][0] == "candidate"):
        flag("name", suite.candidate_label(plan))
    for call in plan.get("expected_calls", []):
        flag("expect_call", call)
    for key, option in (
        ("compile_triangles", "--expect-compiled-triangles"),
        ("expandable", "--expandable"),
        ("screen", "--screen"),
        ("matched_screen", "--matched-screen"),
        ("also_cueq", "--also-cueq"),
        ("shared_readinto", "--shared-readinto"),
    ):
        if plan.get(key):
            args.append(option)
    if not plan.get("changes"):
        args.append("--allow-identical")
    args.append("--profile" if plan.get("profiles") else "--no-profile")
    nodes = (
        ' --node "${WORKERS:?set two comma-separated workers}"'
        if plan.get("nodes") == 2
        else ""
    )
    return shlex.join(args) + nodes + " --submit"


def view(file, trace):
    data = json.loads(file.read_bytes())
    if set(data) != set(trace["windows"]):
        raise ValueError(f"Wrong trace steps in {file}")
    for step, w in data.items():
        ref = trace["windows"][step]
        for key, value in (
            ("wall_ms", w["wall"]),
            ("gpu_busy_ms", sum(b[0] for b in w["bins"])),
            ("gpu_work_ms", sum(v for _, v in w["stacks"])),
        ):
            if abs(value - round(ref[key] * 1e6)) > 1:
                raise ValueError(f"{file} {step} disagrees with {key}")
    return data


def check_curves(folder, report):
    plan = report["plan"]
    if (plan.get("curve_exports") or "curve_sha256" in report) and suite.curve_hashes(
        folder, plan
    ) != report.get("curve_sha256"):
        raise ValueError("Changed telemetry or timeline export")
    receipt = folder / "curve-receipts.json"
    if receipt.exists() and plan.get("observe"):
        historical = json.loads(receipt.read_bytes())
        for name, digest in suite.curve_hashes(folder, plan).items():
            if historical.get(name) != digest:
                raise ValueError(f"Changed historical export {name}")


def step_series(folder, plan, observed):
    path = folder / "steps.csv"
    if not observed:
        return {}
    per = plan["per_node"]
    world = per * plan["nodes"]
    fields = ("watts", "temp", "gpu", "memory", "used_gib", "seconds", "joules")
    series = {key: {str(rank): [] for rank in range(world)} for key in observed}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            rank = row["rank"]
            values = series.get(row["arm_round"], {}).get(rank)
            if (
                values is None
                or int(row["step"]) != 201 + len(values)
                or row["phase"] != ("warmup" if len(values) < 20 else "timed")
                or int(row["node"]) != int(rank) // per
            ):
                raise ValueError(f"Unexpected rank, step or phase in {path}")
            point = [float(row[k]) for k in fields]
            if not all(map(math.isfinite, point)) or point[-2] <= 0 or point[-1] < 0:
                raise ValueError(f"Invalid telemetry in {path}")
            values.append(point)
    for key, ranks in series.items():
        if any(len(v) != 200 for v in ranks.values()):
            raise ValueError(f"Incomplete telemetry for {key}")
        for phase, window in (("warmup", slice(0, 20)), ("timed", slice(20, None))):
            total = math.fsum(
                p[-1] for points in ranks.values() for p in points[window]
            )
            if not math.isclose(total, observed[key][phase]["joules"], rel_tol=1e-7):
                raise ValueError(f"Energy mismatch for {key}")
    return series


def power_limits(folder, report, jobs):
    """Pool raw NVML readings per arm and round, independent of the chart rank."""
    observed = report.get("observations", {}).get("runs", {})
    plan = report["plan"]
    hashes = report.get("observation_sha256", {})
    result = {}
    for key in observed:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Unexpected observation key")
        files = sorted((folder / "observations" / key).glob("gpu-*.json"))
        records = []
        for path in files:
            if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unsafe sensor file")
            content = path.read_bytes()
            if (hashes or plan.get("observation_hashes")) and hashes.get(
                f"{key}/{path.name}"
            ) != hashlib.sha256(content).hexdigest():
                raise ValueError(f"Changed GPU telemetry for {key}")
            records.append(json.loads(content))
        if not any("limit_w" in s for r in records for s in r["samples"]):
            continue
        per = plan["per_node"]
        world = per * plan["nodes"]
        if len(records) != world or len({r["device"] for r in records}) != world:
            raise ValueError(f"Incomplete GPU coverage for {key}")
        samples = []
        joules = 0
        for rank, r in enumerate(records):
            if (
                files[rank].name != f"gpu-{rank:05d}.json"
                or r["rank"] != rank
                or (key in jobs and jobs[key] != r["job"])
            ):
                raise ValueError(f"Wrong GPU or job for {key}")
            if not all(
                type(s.get("limit_w")) in (int, float)
                and math.isfinite(s["limit_w"])
                and s["limit_w"] > 0
                for s in r["samples"]
            ):
                raise ValueError(f"Incomplete or invalid power limits for {key}")
            (_, timed), _ = observations.device(r, per)
            joules += timed["joules"]
            samples.extend(hopper_report.timed_samples(r))
        if not math.isclose(joules, observed[key]["timed"]["joules"], rel_tol=1e-7):
            raise ValueError(f"GPU energy mismatch for {key}")
        distribution = hopper_report.distribution(samples)
        result[key] = dict(samples=distribution["samples"], **distribution["power"])
    return result


def seed_extension(root, folder, report):
    """Verify the adjacent export and keep its fixed contrast separate from A/B."""
    if folder == root:
        return
    path = folder.with_name(folder.name + "-seeds.json")
    if not path.exists() and not path.is_symlink():
        return
    if (
        path.is_symlink()
        or not path.is_file()
        or not path.resolve().is_relative_to(root)
    ):
        raise ValueError("Unsafe evaluation extension")
    try:
        plan = report["plan"]
        if extend_seeds.read(folder / "plan.json") != plan or set(
            report["timings"]
        ) != set(plan["arms"]):
            raise ValueError("Mismatched training plan")
        content = path.read_bytes()
        saved = json.loads(content)
        # analyze binds the source digest, recomputes the original screen,
        # then rechecks all checkpoints and panels with suite.quality.
        verified = extend_seeds.analyze(
            folder, {k: saved[k] for k in ("source", "job", "scores")}
        )
        if verified != saved:
            raise ValueError("Changed evaluation results")
        backend = verified["backend"]
        rows = [
            dict(
                seed=row["seed"],
                control=row["selection"][backend],
                candidate=row["selection"]["candidate"],
                delta=row["delta"],
            )
            for row in verified["per_seed"]
        ]
        mean = {k: fmean(r[k] for r in rows) for k in ("control", "candidate", "delta")}
        if not math.isclose(mean["delta"], verified["delta"], abs_tol=1e-12):
            raise ValueError("Inconsistent selection mean")
    except (KeyError, TypeError, ValueError, StopIteration, OSError) as exc:
        raise ValueError(f"Invalid evaluation extension for {folder.name}") from exc
    return dict(
        backend=backend,
        targets=len(suite.PANEL),
        per_seed=rows,
        mean=mean,
        url=quote(path.relative_to(root).as_posix()),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def record(root, path, raw=True):
    d = json.loads(path.read_bytes())
    if d.get("plan", {}).get("case") != "suite" or not d.get("timings"):
        return
    folder = path.parent
    plan = d["plan"]
    obs = d.get("observations", {})
    check_curves(folder, d)
    if "pairs" in plan:
        suite.check_loss_deltas(d["timings"])
    files = {}

    def link(file):
        if (
            file.is_file()
            and file.resolve().is_relative_to(root)
            and not file.is_symlink()
        ):
            files[file.relative_to(folder).as_posix()] = [
                quote(file.relative_to(root).as_posix()),
                file.stat().st_size,
            ]

    for name in (
        "comparison.html",
        "comparison.md",
        "comparison.json",
        "plan.json",
        "candidate.patch",
        "submission/ids",
        "submission/profiles",
        "native-summary.json",
        "training.csv",
        "candidate.csv",
        "steps.csv",
        "infrastructure.csv",
        "kernels.csv",
        "curve-receipts.json",
        "cluster-id",
    ):
        link(folder / name)

    for file in folder.glob("observations/*/gpu-*.json"):
        link(file)
    for file in folder.glob("quality/*/*/scores.json"):
        link(file)
    patch = folder / "candidate.patch"
    if plan.get("patch_sha256") and (
        not patch.is_file()
        or hashlib.sha256(patch.read_bytes()).hexdigest() != plan["patch_sha256"]
    ):
        raise ValueError(f"Patch mismatch at {folder}")
    if not patch.exists() and plan.get("compile_triangles") and folder.parent != root:
        shared = folder.parent / "candidate.patch"
        if (
            shared.is_file()
            and hashlib.sha256(shared.read_bytes()).hexdigest()
            == "b5bb41b4ce2f033079504d93f56c77d817c364aad8479feb9b6c124386417306"
        ):
            files["shared candidate.patch"] = [
                quote(shared.relative_to(root).as_posix()),
                shared.stat().st_size,
            ]
    jobs = {}
    for name in ("ids", "profiles"):
        f = folder / "submission" / name
        if f.is_file():
            for line in f.read_text().splitlines():
                side, key, job = line.split()
                jobs[key] = job
    env = {}
    for f in folder.glob("*/runs/compare-*/summary.json"):
        job = f.parent.name.split("-")[-1]
        if job in jobs.values():
            s = json.loads(f.read_bytes())
            env[job] = {
                k: s.get(k)
                for k in (
                    "torch_version",
                    "device",
                    "precision",
                    "matmul_precision",
                    "world_size",
                    "provenance",
                )
            }
            link(f)
    traces = {}
    for arm, rank in raw_profiles.profiles(folder):
        name = f"{arm}-profile"
        f = folder / "observations" / (name + ".json")
        link(f)
        trace = next(
            t for t in json.loads(f.read_bytes())["traces"] if t["rank"] == rank
        )
        v = folder / "views" / f"{name}-{rank}.json"
        link(v)
        if raw:
            for ext in ("nsys-rep", "sqlite"):
                p = folder / "raw" / f"{arm}-rank-{rank}.{ext}"
                receipt = p.with_name(p.name + ".sha256")
                if p.is_file() and p.stat().st_size and receipt.is_file():
                    with p.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if receipt.read_text().strip() != f"{digest}  {p.name}":
                        raise ValueError(f"Raw checksum mismatch for {p.name}")
                    link(p)
                    link(receipt)
        traces.setdefault(arm, []).append(
            dict(rank=rank, steps=view(v, trace) if v.is_file() else {})
        )
    series = step_series(folder, plan, obs.get("runs", {}))
    result = dict(
        path=folder.relative_to(root).as_posix(),
        cluster=raw_profiles.read_receipt(folder),
        name=suite.candidate_label(plan),
        plan=plan,
        jobs=jobs,
        env=env,
        timing=d["timings"],
        training=training.load(folder, d),
        quality=d.get("quality"),
        command=replay(plan),
        files=files,
        traces=traces,
        profiles=obs.get("profiles", {}),
        infra={k: v["timed"] for k, v in obs.get("runs", {}).items()},
        series=series,
    )
    extension = seed_extension(root, folder, d)
    if extension:
        result["seed_extension"] = extension
    power = power_limits(folder, d, jobs)
    if power:
        result["power"] = power
    return result


def archive_report(destination, root, runs, legacy, page):
    """Export only linked measurements. Never recurse through private trace folders."""
    names = {url for run in runs for url, _ in run["files"].values()}
    names.update(url for _, url in legacy)
    extensions = {
        r["seed_extension"]["url"]: r["seed_extension"]["sha256"]
        for r in runs
        if "seed_extension" in r
    }
    names.update(extensions)
    # Include standalone report figures and verification receipts without
    # copying unrelated files from the results directory.
    for run in runs:
        folder = root / run["path"]
        for pattern in (
            "performance.svg",
            "loss.svg",
            "quality.svg",
            "infrastructure.svg",
            "telemetry.svg",
            "replay.svg",
            "*/preflight/core",
            "*/preflight/helpers",
            "*/*-off.*/audit.json",
            "*/runs/compare-*/verified.json",
            "*/runs/compare-*/dispatch.json",
            "*/runs/compare-*/compiler-*.json",
        ):
            for file in folder.glob(pattern):
                if file.is_file() and not file.is_symlink():
                    names.add(quote(file.relative_to(root).as_posix()))
    for _, url in legacy:
        parent = (root / unquote(url)).parents[1]
        for file in (parent / "run-index.csv", parent / "visuals/RUNS.html"):
            if file.is_file() and file.is_relative_to(root):
                names.add(quote(file.relative_to(root).as_posix()))
    legacy_urls = {url for _, url in legacy}
    with zipfile.ZipFile(destination, "x") as archive:
        archive.writestr(zipfile.ZipInfo("dashboard.html"), page, zipfile.ZIP_DEFLATED)
        for url in sorted(names):
            name = unquote(url)
            path = root / name
            if "raw" in path.relative_to(
                root
            ).parts or not path.resolve().is_relative_to(root):
                raise ValueError(f"Unsafe archive entry {name}")
            content = path.read_bytes()
            if (
                url in extensions
                and hashlib.sha256(content).hexdigest() != extensions[url]
            ):
                raise ValueError("Evaluation extension changed during export")
            if url in legacy_urls:
                # Legacy pages refer to a separate, much larger profiling tree.
                def portable_link(match, base=path.parent):
                    label, target = match.groups()
                    if target.startswith(("http://", "https://", "#")):
                        return match.group()
                    resolved = (base / target.split("#")[0]).resolve()
                    if (
                        resolved.is_relative_to(root)
                        and quote(resolved.relative_to(root).as_posix()) in names
                    ):
                        return match.group()
                    return label + " (full profiling archive)"

                content = re.sub(
                    r"!?\[([^\]]+)\]\(([^)]+)\)", portable_link, content.decode()
                ).encode()
            archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED)


def build(root, raw=True, archive=None):
    root = root.resolve()
    target = root / "dashboard.html"
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if target.exists():
            with target.open() as stream:
                if not stream.readline().startswith(MARKER):
                    raise ValueError(f"Refusing to overwrite unrelated {target}")
        runs = []
        legacy = []
        for directory, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "raw")
            base = Path(directory)
            if "comparison.json" in files and "comparison.html" in files:
                item = record(root, base / "comparison.json", raw and not archive)
                if item:
                    runs.append(item)
                    dirs.clear()
            if "run-index.csv" in files and (base / "visuals/RUNS.html").is_file():
                with (base / "run-index.csv").open() as stream:
                    for row in csv.DictReader(stream):
                        page = base / row["result"]
                        if page.is_file() and page.resolve().is_relative_to(root):
                            legacy.append(
                                [row, quote(page.relative_to(root).as_posix())]
                            )
        if not runs:
            raise ValueError("No completed suite reports found")
        runs.sort(
            key=lambda r: (
                max([int(x) for x in r["jobs"].values() if x.isdigit()] or [0]),
                r["path"],
            ),
            reverse=True,
        )
        data = json.dumps(
            dict(runs=runs, legacy=legacy), allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        template = Path(__file__).with_name("dashboard.html").read_text()
        template = template.replace(
            "/* TRAINING_JS */", Path(__file__).with_name("training.js").read_text()
        )
        page = template.replace("DASHBOARD_DATA", data)
        if archive:
            archive_report(archive, root, runs, legacy, page)
            return archive
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as out:
            out.write(page)
        os.replace(out.name, target)
    finally:
        os.close(fd)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--portable", action="store_true", help="Exclude private raw-file links"
    )
    p.add_argument(
        "--archive",
        type=Path,
        help="Write a new portable ZIP without private raw profiles",
    )
    args = p.parse_args()
    print(build(args.root, not args.portable, args.archive))
