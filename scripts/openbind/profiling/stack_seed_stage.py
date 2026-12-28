"""Build a private eight-rank input audit and cuEq parent for training seed 43."""

import sys
from pathlib import Path
from shutil import copyfile

if __package__:
    from scripts.openbind.profiling import rerun
else:
    import rerun


def replace_once(source, needle, new):
    if source.count(needle) != 1:
        raise ValueError("Changed audit source")
    return source.replace(needle, new)


def stage(path):
    path = Path(path)
    if path.is_symlink() or any(path.iterdir()):
        raise ValueError("Expected a new empty staging directory")
    source = path / "src"
    source.mkdir()
    rerun.snapshot(source, rerun.BASE)
    for item in (
        rerun.ROOT / "docs/research/baseline.py",
        *(
            rerun.HERE.parent / name
            for name in (*rerun.PILOT, "audit_loader.py", "audit.sbatch")
        ),
    ):
        target = source / item.relative_to(rerun.ROOT)
        if item.is_symlink() or not item.is_file():
            raise ValueError("Missing pilot source")
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(item, target)
    tools = source / "scripts/openbind"
    loader = tools / "audit_loader.py"
    original = loader.read_text()
    if (
        rerun.sha(loader)
        != "6295f30b236e7e8a15eaff0bddd339802f2ba3769cd1ce4e0885fffbbff8341d"
    ):
        raise ValueError("Unexpected audit helper")
    # Only inspect a shape on a batch that has already passed the pilot's checks.
    key = '        "valid_tokens": valid,'
    patched = replace_once(
        original, key, key + '\n        "height": int(batch["atom_mask"].shape[-1]),'
    )
    compile(patched, loader.name, "exec")
    loader.write_text(patched)
    for script, output in (
        ("audit.sbatch", "audit.sbatch"),
        ("pilot.sbatch", "parent.sbatch"),
    ):
        text = (tools / script).read_text()
        if script == "pilot.sbatch":
            if text.count("$STAGE/src") != 2:
                raise ValueError("Unexpected parent source")
            text = text.replace("$STAGE/src", "$OF3_SOURCE")
        env = """set -euo pipefail
[[ $SLURM_NTASKS == 8 && $SLURM_JOB_NUM_NODES == 1 ]]
export RUNTIME=8399 OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=8
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c manifest.sha256
export OF3_SOURCE="$PWD/src"
"""
        text = replace_once(text, "set -euo pipefail\n", env)
        (path / output).write_text(text)
    manifest = path / "manifest.sha256"
    files = sorted(x for x in path.rglob("*") if x.is_file())
    manifest.write_text(
        "".join(f"{rerun.sha(f)}  {f.relative_to(path)}\n" for f in files)
    )
    return rerun.sha(manifest)


if __name__ == "__main__":
    print(stage(sys.argv[1]))
