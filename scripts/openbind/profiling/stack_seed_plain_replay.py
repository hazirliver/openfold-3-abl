"""Bind the two standard optimizer endpoints to their saved replay files.

Pipe --emit into PYTHONPATH=candidate/src python3 -BS - in the private
campaign. Pipe its anonymous totals to --check locally. This supplements
the timing audit. It does not restore tensors or execute pickle instructions.
"""

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import stack_seed_plain_power as power
from scripts.openbind.profiling.hopper_checks import expect, require, unique

# PCG64 state after 400 scalar integers(0, 4) draws from default_rng(43).
RECYCLE_STATE = "9c5c0af7f3d799c6d9e3ffbaf82484bb3a3ff215113956cd599787792aef0c00"
TOTALS = dict(
    verified_checkpoints=2,
    matched_sidecars=16,
    matched_identities=16,
    matched_recycle_states=16,
    matched_replay_ranks=8,
)


def _verify(path, pin):
    require(path.resolve(strict=True) == path and path.is_file())
    require(path.stat().st_size <= 16 << 20)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == pin)


def _endpoint(run, audit):
    receipt = audit._load(run / "verified.json")
    require(
        receipt["global_step"] == 400
        and receipt["next_epoch"] == 2
        and receipt["lr"] == 0.0003
        and receipt["model_entries"] == receipt["ema_entries"] == 4890
        and receipt["adam_slots"] == 4147
    )
    link = run / "checkpoints/last.ckpt"
    target = link.resolve(strict=True)
    require(target.parent == link.parent and target.suffix == ".ckpt")
    require(audit._file(target).stat().st_size <= 16 << 30)
    require(audit._digest(target) == receipt["sha256"])
    key = "openbind_replay_sha256"
    hashes = audit._metadata(target, {key})[key]
    require(type(hashes) is list and len(hashes) == len(set(hashes)) == 8)
    folder = run / "replay/epoch-00002"
    paths = [folder / f"rank-{rank:05d}.pt" for rank in range(8)]
    require(sorted(folder.iterdir()) == paths)
    for rank, path in enumerate(paths):
        require(audit._file(path).stat().st_size < 1 << 20)
        require(audit._digest(path) == hashes[rank])
        state = audit._metadata(path, {"identity", "recycles"})
        require(
            state["identity"]
            == dict(
                format=1,
                rank=rank,
                world_size=8,
                epoch=2,
                step=400,
                data_seed=43,
                workers=1,
                batch_size=1,
                epoch_len=1600,
                device="cuda",
            )
            and audit._hash(state["recycles"], canonical=True) == RECYCLE_STATE
        )
    return target, hashes


def _read(campaign, plan, helpers, tool, reader, jobs):
    root = Path.cwd()
    require(root.name == campaign)
    src = root / "candidate/src"
    manifest = root / "candidate/preflight/helpers"
    _verify(root / "plan.json", plan)
    _verify(manifest, helpers)
    for line in manifest.read_text().splitlines():
        pin, name = line.split("  ", 1)
        _verify(src / name, pin)
    _verify(src / tool, reader)
    sys.path.insert(0, str(src))
    sys.pycache_prefix = "/dev/null"
    from scripts.openbind.profiling import stack_seed_pair as pair

    require(Path(pair.__file__) == src / tool)
    require(Path(pair.audit.__file__) == (src / tool).with_name("stack_seed_audit.py"))
    pair.validate_plan(pair.audit._load(root / "plan.json"))
    arms = list(zip(pair.KEYS, jobs, strict=True))
    require(
        pair.audit._file(root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in arms]
    )
    runs = []
    for key, job in arms:
        attempt = pair.compare_runs.attempt(root, "candidate", key)
        marker = attempt / "verified"
        run = pair.compare_runs.run_path(attempt)
        require(
            marker.resolve(strict=True) == marker
            and marker.is_file()
            and pair.audit._file(attempt / "id").read_text().strip() == str(job)
            and run == root / "candidate/runs" / f"compare-turbo-768-{job}"
        )
        runs.append(run)
    (first, a), (second, b) = [_endpoint(run, pair.audit) for run in runs]
    require(not first.samefile(second) and a == b)
    return TOTALS


def emit():
    pins = (
        power.CAMPAIGN,
        power.trial.PLAN,
        power.HELPERS,
        power.trial.reader.TOOL,
        power.READER,
        power.SPEC.jobs,
    )
    source = "\n".join(map(inspect.getsource, (require, _verify, _endpoint, _read)))
    return f"""import hashlib, json, sys
from pathlib import Path
RECYCLE_STATE = {RECYCLE_STATE!r}
TOTALS = {TOTALS!r}
{source}
try:
    print(json.dumps(_read(*{pins!r}), sort_keys=True))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next and tb.tb_next.tb_frame.f_code.co_name != "require":
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit(f"Replay check failed in {{name}} at {{tb.tb_lineno}}")
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit", action="store_true")
    modes.add_argument("--check", action="store_true")
    if parser.parse_args().emit:
        print(emit(), end="")
    else:
        expect(json.load(sys.stdin, object_pairs_hook=unique), TOTALS)
        print(json.dumps(TOTALS, sort_keys=True))


if __name__ == "__main__":
    main()
