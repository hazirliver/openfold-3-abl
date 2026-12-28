"""Build the private, control-first 384-token freeze pair for seed 43.

Use python3 -BS -m scripts.openbind.profiling.zip_seed_freeze EMPTY_DIR.
Rehearse with bash run_pair.sh dry in a disposable copy. For both clean
continuations, restore 9662 on the same eight devices and replay audit 9634.
The original seed-42 builder, frozen window and training code remain unchanged.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scripts.openbind.profiling import rerun, stack_seed_audit, zip_compare
from scripts.openbind.profiling import zip_freeze_pair as freeze
from scripts.openbind.profiling import zip_seed_parity as parity
from scripts.openbind.profiling.stack_seed_stage import replace_once

require = freeze.require
TOOLS = Path(freeze.TOOLS)
PROOF = "docs/research/profiling/hopper-20261225/zip-seed43-wide-12-parity.json"
CPU_SHA = "e0da54beddf136cf0cf369b6c097ea51babfb24ec1ced4b3a818d7bbac59708f"
JOB = 9676
ROOT = rerun.ROOT
ORIGINAL = "09ac984d66e1642e68e57d1b31fa78d3994320e2a82449746c3c052e44dec86b"
LAUNCHER = "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f"
INPUTS = dict(
    train_seed=43,
    parent_job=9662,
    audit_job=9634,
    seed_receipt_sha256=parity.SEED,
)


def proof():
    """Qualify the exact bytes that will enter the two helper manifests."""
    path = ROOT / PROOF
    require(
        freeze.graph.digest(CPU_SHA) and path.is_file() and not path.is_symlink(),
        "Missing pinned 9676 proof",
    )
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CPU_SHA, "Changed 9676 proof")
    parity.validate(
        json.loads(raw, object_pairs_hook=stack_seed_audit._unique), job=JOB
    )
    return raw


def pilot():
    row = stack_seed_audit._load(
        (rerun.ROOT / PROOF).with_name("stack-seed43-parent.json")
    )
    require(
        stack_seed_audit._hash(row, canonical=True) == parity.SEED,
        "Changed 9634/9662 pilot",
    )
    return row


def rewrite(path, edits):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
        "Expected a private source copy",
    )
    text = path.read_text()
    for old, new in edits.items():
        text = replace_once(text, old, new)
    if path.suffix == ".py":
        compile(text, path.name, "exec")
    path.write_text(text)
    return rerun.sha(path)


def launcher(root):
    # Only the depth-12 receiver branch in each launcher may use seed 43.
    anchor = """os.environ['PARENT'] != 'parent-cueq-384-8051'
     or os.environ['RUNTIME'] != '8399'
     or stage / os.environ['AUDIT_384'] != stage / 'audit-8047'):
  raise ValueError('Wrong depth-12 receiver parent, runtime or audit')"""
    return rewrite(
        root / "run_pair.sh",
        {anchor: anchor.replace("8051", "9662").replace("8047", "9634")},
    )


def overlay(tools, seed):
    worker = rewrite(
        tools / "zip_worker.py",
        {
            'env["OF3_TRAIN_SEED"] == "42"': 'env["OF3_TRAIN_SEED"] == "43"',
            'plan.get("train_seed") == 42': 'plan.get("train_seed") == 43',
            "data.data_seed == 42": "data.data_seed == 43",
        },
    )
    queue = rewrite(
        tools / "queue_thread.py",
        {
            "data.data_seed == 42": "data.data_seed == 43",
            "sampler.seed == 42": "sampler.seed == 43",
        },
    )
    rewrite(
        tools / "stack_placement.py",
        {
            '"parent-cueq-384-8051"': '"parent-cueq-384-9662"',
            "        seed=42,\n        data_seed=42,": (
                "        seed=43,\n        data_seed=43,"
            ),
        },
    )
    guard = """$OF3_TRAIN_SEED == 42 && $node != *,* ]]
    [[ -z ${OF3_OUTER_ONLY:-} && -z ${OF3_REPLAY:-} && ! -e $tools/phase_clock.py ]]"""
    rewrite(tools / "launch.sh", {guard: guard.replace("42", "43")})
    # 9676 carries the per-rank volumes that first shipped with the 16-rank
    # replay. Reuse its three-window check with the actual eight-rank geometry.
    rewrite(
        tools / "zip_compare.py",
        {
            zip_compare.WIDE_PROOF: PROOF,
            zip_compare.WIDE_SHA: CPU_SHA,
            zip_compare.WIDE_MANIFEST: parity.MANIFEST,
            "WIDE_JOB = 9330": f"WIDE_JOB = {JOB}",
            zip_compare.WIDE_HELPERS[str(TOOLS / "zip_worker.py")]: worker,
            "        train_seed=42,": f"        **{INPUTS!r},",
            "ranks = range(16 if proof16 is not None else 8)": "ranks = range(8)",
        },
    )
    # The first update has three recycles. Each extra forward pass adds
    # 120 attention and 104 multiply calls. The graph and clip counts stay fixed.
    dispatch = {
        '"_cueq_triangle_attn": 376': '"_cueq_triangle_attn": 616',
        '"_cueq_triangle_mult": 328': '"_cueq_triangle_mult": 536',
    }
    rewrite(tools / "graph_depth.py", dispatch)
    reader = rewrite(
        tools / freeze.READER,
        {
            **dispatch,
            "import json\n": "import hashlib\nimport json\n",
            '("receiver_first" not in plan or plan["receiver_first"] is True)': (
                '"receiver_first" not in plan'
            ),
            "rerun.ZIP_RECEIVER_SHA256": repr(queue),
            'zip_compare.check_stream(folder, "candidate", expected)': (
                "cpu = graph.read(Path(zip_compare.__file__).resolve().parents[3]"
                " / zip_compare.WIDE_PROOF)\n"
                '    zip_compare.check_stream(folder, "candidate", '
                "expected, proof16=cpu)"
            ),
            'audit == "audit-8047"': (
                'audit == "audit-9634"\n'
                "        and hashlib.sha256(json.dumps(graph.read(attempt / "
                '"audit.json")["epochs"], sort_keys=True, separators=(",", ":"))'
                f".encode()).hexdigest() == {seed['audit384_sha256']!r}\n"
                '        and summary["provenance"]["source"] == '
                f"{seed['checkpoint_sha256']!r}\n"
                '        and summary["input_hashes"]["recycles"] == '
                f"{seed['recycles_sha256']!r}"
            ),
            "        and sync_job != receive_job": (
                "        and zip_compare.WIDE_JOB < sync_job < receive_job"
            ),
            "        cpu_job=zip_compare.WIDE_JOB,": (
                "        cpu_job=zip_compare.WIDE_JOB,\n"
                "        train_seed=43, parent_job=9662, audit_job=9634,"
            ),
        },
    )
    pair = rewrite(tools / freeze.PAIR, {freeze.PINS[freeze.READER]: reader})
    return dict(receiver_sha256=queue, freeze_pair_sha256=pair)


def verify(root):
    """Read the plan via the staged imports, never the historical reader."""
    subprocess.run(
        [
            sys.executable,
            "-IBS",
            "-c",
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path('candidate/src').resolve()))\n"
            "from scripts.openbind.profiling import zip_receive\n"
            "zip_receive._stage(Path.cwd())",
        ],
        cwd=root,
        check=True,
    )


def build(root):
    root = Path(root).absolute()
    require(root.resolve() == root and not any(root.iterdir()), "Expected empty root")
    raw = proof()
    seed = pilot()
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        zip_wide_12=True,
        zip_receiver_pair=True,
        zip_gc_clean=True,
        turbo_runtime=8399,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    freeze.adapt(root, plan)
    require(plan["launcher_sha256"] == LAUNCHER, "Changed original launcher")
    plan.update(INPUTS, launcher_sha256=launcher(root), zip_parity_sha256=CPU_SHA)
    for side in zip_compare.SIDES:
        src = root / side / "src"
        manifest = root / side / "preflight/helpers"
        require(rerun.sha(manifest) == ORIGINAL, "Changed original freeze snapshot")
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        keys.remove(zip_compare.WIDE_PROOF)
        require(
            Path(PROOF).parent == Path(zip_compare.WIDE_PROOF).parent
            and not (src / PROOF).exists(),
            "Expected a new private replay receipt",
        )
        (src / zip_compare.WIDE_PROOF).rename(src / PROOF)
        (src / PROOF).write_bytes(raw)
        keys.add(PROOF)
        plan.update(overlay(src / TOOLS, seed))
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    verify(root)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(build(parser.parse_args().directory), indent=2))
