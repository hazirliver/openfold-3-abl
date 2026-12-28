"""Build a disposable two-node, seed-43 compiled vs batched optimizer pair.

Pass the two stage-relative 768 smoke runs via --scale-after and
--optimizer-after. Two worker names rehearse the pair locally. Use --emit
instead of the workers to print the matching reader for the campaign root.
Both arms resume parent 8529 with background delivery and CPU audit 9673.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_seed_audit as audit
from scripts.openbind.profiling import stack16_seed_optimizer as prefix
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

QUEUE = "2f12f2695b582b7eb77c0aff761ccfd6b54154e39687c84aa495576f2b519a9a"
DELIVERY_RANK = "7e925e6266e65174e3d22a8875092c952ecec639e6a06ca0c9c8b03e07c1ac6b"
OPTIMIZER_RANK = "9d3ee26dce97525cf76c8bc1ef59457de0b049be3c0cf3e3e108f8849532b6e9"
# The optimizer builder checks both intermediate delivery launchers and
# the final pair launchers. The seed and parent guards changed in all four.
SOURCE = "d3930647d46ffb774470f2420aca8d9f97ab6520454aa8e463e0d858b60a9f23"
LAUNCH = "0cb288ef276ab699c15aada3631355695ac5eb3180fc102e4c7036bffba1e1a7"
PAIR_OUT = "dfe98c34bec62af344fedc5a73b5cadae05db2b264e1ec700e7ee52596cd5c0c"
LAUNCH_OUT = "b1ec53e95cde9bfd5b575069185b26535c5ee69371201f4f442e36d28af905b9"

_INPUTS = {
    "receive_rank.py": rerun.RECEIVE_RANK_SHA256,
    "hopper_tails.py": (
        "68f2d0b993cd359ed3a045b0ac9d7e31f2b3eb4214719fb4ed498daab671529d"
    ),
    "stack16_delivery.py": (
        "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
    ),
    "stack16_optimizer.py": (
        "ae6f999c2069d5c9ccee4f82d1d10f57161258863bab7312381ffa00b44c6b05"
    ),
    "stack16_delivery_rank.py": (
        "ddf7621ccea7eb89958e54578615839d1bfca7f2f3b1a458d3542f4e6d74c965"
    ),
    "stack16_optimizer_rank.py": (
        "d38babeb579485402f74c4d8a04f037de5b4aa538585a07ad40b5957acfa0854"
    ),
    "stack16_delivery_prepare.py": (
        "01ce27251335d070d84f01fe2fa9c6862c823eb2f4332f8c4622a177f4d63189"
    ),
    "stack16_optimizer_prepare.py": (
        "5ca5714066e3f1fe1e78c1fc00bd65b04ebcfa4da664b5ca03e62d0d43711ad6"
    ),
}
_RUN = re.compile(
    r"profiling/repeat-([a-zA-Z0-9]{8})/candidate/runs/compare-turbo-768-([1-9][0-9]*)"
)


def _references(plain, optimizer):
    require(type(plain) is type(optimizer) is str)
    first, second = _RUN.fullmatch(plain), _RUN.fullmatch(optimizer)
    require(
        first
        and second
        and first[1] != second[1]
        and 9673 < int(first[2]) < int(second[2])
    )


def _builder(folder):
    # Local builder only. Preserve the original span and uniqueness checks
    # without copying a ZIP campaign or installing its worker on either arm.
    helper = rerun.HERE / "zip16_receive_prepare.py"
    require(
        helper.resolve(strict=True) == helper and rerun.sha(helper) == prefix.PREPARE
    )
    src = helper.read_text()
    header = (
        "from scripts.openbind.profiling.graph_depth import require\n"
        'TOOLS = "scripts/openbind/profiling"\n\n\n'
    )
    text = (
        header
        + src[src.index("def change(") : src.index("def handoff(")]
        + src[src.index("def expand_rank_guards(") : src.index("# Preserve the normal")]
    )
    compile(text, helper.name, "exec")
    with (folder / helper.name).open("x") as out:
        out.write(text)
    for name, digest in _INPUTS.items():
        path = rerun.HERE / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == digest)
        with (folder / name).open("xb") as out:
            out.write(path.read_bytes())

    for name, digest in (
        ("stack16_delivery_rank.py", DELIVERY_RANK),
        ("stack16_optimizer_rank.py", OPTIMIZER_RANK),
    ):
        replace(
            folder / name,
            _INPUTS[name],
            [
                ('OF3_TRAIN_SEED="42"', 'OF3_TRAIN_SEED="43"', 1),
                (
                    'PARENT="parent-native-384-8433"',
                    'PARENT="parent-native-384-8529"',
                    1,
                ),
            ],
        )
        require(rerun.sha(folder / name) == digest)
    # First validate the original eight-rank queue, then its rank expansion.
    # The final two guards are seed-specific and apply equally to both arms.
    name = "stack16_delivery_prepare.py"
    expand = "    expand_rank_guards(queue, receiver)\n"
    queue = (
        expand
        + f'''    change(queue, {{
        "data.data_seed == 42": "data.data_seed == 43",
        "sampler.seed == 42": "sampler.seed == 43",
    }})
    require(rerun.sha(queue) == "{QUEUE}", "Wrong seed-43 queue")
'''
    )
    replace(folder / name, _INPUTS[name], [(expand, queue, 1)])
    name = "stack16_optimizer_prepare.py"
    replace(
        folder / name,
        _INPUTS[name],
        [
            (
                "3086c915c0bea14154f1235af51918f4dcd819557aa2189a1a16c6a4e87e88c1",
                SOURCE,
                1,
            ),
            (
                "b0e2285f005f5e1c28ed01cc31260e97665a6c6907cd4897daac8a35e51d2c91",
                LAUNCH,
                1,
            ),
            (
                "6d9114be270d77576b1c966c5092bc1895480a70b3d608c847d52afaeaa28460",
                PAIR_OUT,
                1,
            ),
            (
                "ff60ddfba5c91a53a8efb90e405201a6de658f920d175976455917cc1661630c",
                LAUNCH_OUT,
                1,
            ),
        ],
    )


def stage(root, plain, optimizer, receipt):
    """Create a fresh builder. The two supporting smoke runs must be distinct."""
    _references(plain, optimizer)
    require(type(receipt) is dict)
    audit.validate(receipt, 9673)
    from scripts.openbind.profiling import stack16_seed_pair_reader

    folder = prefix.stage(Path(root))
    _builder(folder)
    # The reader embeds this flat receipt in the helper source. Preserve its
    # digest when the input JSON has been serialized in a different key order.
    canonical = dict(sorted(receipt.items()))
    stack16_seed_pair_reader.adapt(folder, plain, optimizer, canonical)
    prefix._check(folder)
    return folder


def launch(nodes, plain, optimizer, action="dry", receipt=prefix.smoke.PILOT):
    require(
        action in ("dry", "check", "submit", "emit")
        and (
            not nodes
            if action == "emit"
            else (
                len(nodes) == 2
                and len(set(nodes)) == 2
                and all(re.fullmatch(r"worker-([0-9]|10)", n) for n in nodes)
            )
        )
    )
    require(receipt.resolve(strict=True) == receipt and receipt.is_file())
    report = json.loads(receipt.read_bytes(), object_pairs_hook=unique)
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "pair", plain, optimizer, report)
        if action == "emit":
            sys.stdout.write((folder / "stack16_optimizer.py").read_text())
            return
        cmd = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            "--stack-16",
            "--stack-16-optimizer",
            "--scale-after",
            plain,
            "--optimizer-after",
            optimizer,
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--turbo-runtime",
            "8399",
            "--shared-prefetch",
            "8",
            "--crop",
            "768",
            "--node",
            ",".join(nodes),
            "--train-seed",
            "43",
            "--parent-job",
            "8529",
            "--audit-job",
            "9673",
        ]
        if action != "dry":
            cmd.append("--" + action)
        subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scale-after", required=True)
    cli.add_argument("--optimizer-after", required=True)
    cli.add_argument("nodes", nargs="*")
    mode = cli.add_mutually_exclusive_group()
    for key in ("emit", "check", "submit"):
        mode.add_argument("--" + key, action="store_const", const=key, dest="action")
    args = cli.parse_args()
    launch(args.nodes, args.scale_after, args.optimizer_after, args.action or "dry")
