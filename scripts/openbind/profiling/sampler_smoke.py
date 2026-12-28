"""Add sampler replays to the five-step 9968 diagnostic on one node only."""

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_smoke as base
from scripts.openbind.profiling import rerun, sampler_probe
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "26871bf09335688c69bf1a6a221d624d36c83492b411cdf1bb4e8fc8b9e41906"
PREFIX = "1f09d24c9a00e8995618575b4938818f1a2c39dd7731663c22b0f1d1be887211"
TRACE = "a7b45bd154d4f8a4f759aea3505a33c250d151fd6551ac9d7ac816d61cfa924b"
PINS = dict(
    sampler_transfer="d0979c65cb99391097e824cb7d5a38f3b73e5702b7918ff9944ff10d25a2ee5c",
    sampler_atoms="792c21ce9cd6d9e1b8b55c401f3c44365e1ab5d18930d32bbac6b5fb9119e37e",
    sampler_gather="8e798b159ce7d4874a2352f1e60d3575a163f4512e0489423c55b0e668c31534",
    sampler_mask="d1218ae552c7f4866b0a7733798f344d793914f33537f00709cbc2806d9675db",
    sampler_probe="6491920f5d524a4738fba2d2afefa1ab1751eac829749e5ff3640bc494537197",
    sampler_schedule="50f99b25492be6fe5beed980f34cb1654fd4c66a29de2eca8740e71cb3dac411",
)
HELPERS = "14c7efd0ead5e43b979fd656e6ff8dd7c344af887a76c2cc6165eda219964cb7"
command = base.command


def prior():
    base.prior()
    path = (
        rerun.ROOT / "docs/research/profiling/hopper-20261225/index-adds-768-smoke.json"
    )
    require(path.resolve(strict=True) == path)
    base.validate(json.loads(path.read_bytes(), object_pairs_hook=unique), 9968)


def stage(root):
    folder = base.stage(root)
    for name, pin in PINS.items():
        src = rerun.HERE / (name + ".py")
        target = folder / src.name
        require(
            src.resolve(strict=True) == src
            and rerun.sha(src) == pin
            and not target.exists()
            and not target.is_symlink()
        )
        shutil.copyfile(src, target)
        require(rerun.sha(target) == pin)
    helpers = "            helpers.extend(adds_files(HERE, True))"
    fields = base.FIELDS | {name + "_sha256": pin for name, pin in PINS.items()}
    files = tuple(name + ".py" for name in PINS)
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (repr(base.FIELDS), repr(fields), 2),
            (
                helpers,
                helpers
                + f"\n            helpers.extend(HERE / name for name in {files!r})",
                1,
            ),
        ],
    )
    init = (
        '            instrument(trainer.datamodule, "transfer_batch_to_device", '
        '"transfer")'
    )
    boundary = "            self.fusion.advance(step, rank, out)"
    cleanup = "                self.fusion.remove()"
    replace(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                init,
                "            from scripts.openbind.profiling import sampler_probe\n"
                "            self.sampler_probe = sampler_probe.SamplerProbe(\n"
                "                pl_module.model, trainer.datamodule)\n" + init,
                1,
            ),
            (
                "                self.fusion = Fusion(pl_module.model, plan)",
                "                sampler_probe.sources(plan)\n"
                "                self.fusion = Fusion(pl_module.model, plan)",
                1,
            ),
            (
                boundary,
                boundary + "\n            self.sampler_probe.advance(step, rank, out)",
                1,
            ),
            (
                cleanup,
                cleanup + '\n            if hasattr(self, "sampler_probe"):\n'
                "                self.sampler_probe.remove()",
                1,
            ),
        ],
    )
    verify = "            index_adds_smoke_probe.verify(plan, attempt)"
    replace(
        folder / "prefix.py",
        PREFIX,
        [
            (
                verify,
                verify
                + "\n            from scripts.openbind.profiling import sampler_probe\n"
                "            sampler_probe.verify(plan, attempt)",
                1,
            ),
        ],
    )
    return folder


def launch(folder, node, action="dry"):
    with patch.object(base, "HELPERS", HELPERS):
        base.launch(folder, node, action)


def emit():
    with patch.object(base, "HELPERS", HELPERS):
        script = base.emit()
    anchor = '    data["additions"] = probe.verify(plan, attempt)'
    require(script.count(anchor) == 1)
    script = script.replace(
        anchor,
        anchor + "\n    from scripts.openbind.profiling import sampler_probe\n"
        '    data["sampler"] = sampler_probe.verify(plan, attempt)',
    )
    compile(script, "sampler-smoke", "exec")
    return script


def validate(data, job):
    require(
        type(job) is int and job > 10013 and type(data) is dict and "sampler" in data
    )
    base.validate({k: v for k, v in data.items() if k != "sampler"}, job)
    rows = data["sampler"]
    require(type(rows) is list and len(rows) == 8)
    for rank, records in enumerate(rows):
        sampler_probe.validate(records, rank)
    return data


def coverage(data, job):
    rows = [r for rank in validate(data, job)["sampler"] for r in rank]
    masks = Counter(row["mask"] for row in rows)
    transfers = Counter(row["transfer"] for row in rows)
    checked = sum(row["gather"]["checked"] for row in rows)
    return dict(
        job=job,
        masks=dict(sorted(masks.items())),
        transfers=dict(sorted(transfers.items())),
        checked=checked,
        fallbacks=800 - checked,
        complete_coverage=checked == 800
        and masks["omitted"] == transfers["verified"] == 40,
        schedule_builds=sum(r["schedule"].get("builds", 0) for r in rows),
        schedule_hits=sum(r["schedule"].get("hits", 0) for r in rows),
        atom_checks=sum(r["reuse"]["atom_checks"] for r in rows),
        norm_checks=sum(r["reuse"]["norm_checks"] for r in rows),
        max_cache_bytes=max(
            r["reuse"]["atom_bytes"] + r["reuse"]["norm_bytes"] for r in rows
        ),
        errors={
            key: dict(
                exact=sum(r[key]["exact"] for r in rows),
                mean_relative=sum(r[key]["relative"] for r in rows) / len(rows),
                max_relative=max(r[key]["relative"] for r in rows),
            )
            for key in ("stock", "candidate")
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit", "emit"):
        mode.add_argument("--" + key, action="store_true")
    mode.add_argument("--validate", type=int)
    mode.add_argument("--coverage", type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None or args.coverage is not None:
        require(args.node is None)
        if args.emit:
            print(emit())
        elif args.coverage is not None:
            data = coverage(
                json.load(sys.stdin, object_pairs_hook=unique), args.coverage
            )
            print(json.dumps(data, indent=2, allow_nan=False))
        else:
            data = validate(
                json.load(sys.stdin, object_pairs_hook=unique), args.validate
            )
            print(json.dumps(data, indent=2, allow_nan=False))
        return
    if not args.node:
        cli.error("Expected worker-N")
    prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
