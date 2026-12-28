"""Stage the 44-update TPF memory and phase probe with read-only storage reuse.

The generated timing module rebinds the three empty wheel buffers once per
checkpoint replay. It retains no reference kernels, input snapshots or byte
comparisons. Recheck both the one-call screen and the live VJP before launch.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import phase_followup, phase_report, rerun, tpf_slot60
from scripts.openbind.profiling import tpf_replay_share as micro
from scripts.openbind.profiling import tpf_slot_alias as alias
from scripts.openbind.profiling import tpf_slot_skip as skip
from scripts.openbind.profiling.hopper_checks import require, unique

MICRO = "tpf-replay-share-768.json"
MICRO_SHA256 = "5b1049ab2f5687d1d7e4c8889e8d031d58e5486d085619836de0cabbff5047e4"
ALIAS = "tpf-slot-60-alias.json"
ALIAS_SHA256 = "857d5e80aa8da509fad52610c1085154b081a51f31e93b5dee6c53ce8cb2c3d9"
BASE = "abc61bdfb152aa0a2eed436665e7e920a079a84fc8dd8f431cac163b7ee896fe"
SUITE = "229beac2ca8a27938b441061b044b5e03481d18466d713aea962b64c7c9f69c9"
ENERGY = "f7507c948e6028c51e6dc4248fbe7e12c72037407597942e021e9d437caf702f"
TIMING = "a47e747a26d452d556cf89f53e9db4d5ed36cce8e73a8079cae01967202cd5a9"
PINS = {
    "rerun.py": "c9b858dedca2f1be6f870223d5fb5bd34a791f9aa3ffcc5b5909d875de311401",
    "trace_rank.py": "a17609b2db740d1aaa39ee7d0384122ed0de9dbb8ecdb9ac2f7677709704915b",
    "suite.py": "fcc56d472466f2c78695c64d74300dc46bdc519c8e9411420285f45ded34072f",
    "slot_collectives.py": rerun.SLOT_COLLECTIVES,
    "tpf_slot_observer.py": tpf_slot60.OBSERVER,
    skip.MODULE: TIMING,
}

OLD = """        require(
            original == strides and versions == tuple(t._version for t in stored),
            "mutated slot",
        )
        for dst, src in zip(outputs, stored, strict=True):
            require(dst.data_ptr() != src.data_ptr(), "restore alias")
            dst.copy_(src)
            self.copies += 1"""
NEW = """        addresses = {t.data_ptr() for t in (*stored, *outputs)}
        require(
            original == strides and versions == signature(*stored)
            and len(addresses) == 6
            and all(t.untyped_storage().data_ptr() not in addresses for t in args[:5]),
            "mutated slot or alias",
        )
        for dst, src in zip(outputs, stored, strict=True):
            self._rebind(dst, src)"""


def pins(folder):
    require(all((folder / k).resolve(strict=True) == folder / k for k in PINS))
    verified = skip.pins(folder)
    require(verified == PINS)
    return verified


def stage(root):
    folder = skip.stage(root)
    # Use the exact signature and set_ guards exercised by the VJP probe.
    # The hot path needs neither its observer nor the diagnostic references.
    vjp = rerun.HERE / "tpf_slot_vjp.py"
    require(vjp.resolve(strict=True) == vjp and rerun.sha(vjp) == alias.restore.VJP)
    text = vjp.read_text()
    signature = text[text.index("def signature(") : text.index("def compare(")]
    method = alias.ALIAS[
        alias.ALIAS.index("    def _rebind(") : alias.ALIAS.index("    def _record(")
    ].replace('self.counts["storage_rebindings"]', "self.rebindings")
    tpf_slot60.rewrite(
        folder / skip.MODULE,
        skip.TIMING,
        [
            ("data copies", "storage rebindings", 1),
            (
                "copy_count=3 * LIMIT,",
                "copy_count=0,\n        storage_rebindings=3 * LIMIT,",
                1,
            ),
            ("class _Tracker:", signature + "class _Tracker:", 1),
            ("    def _launch(", method + "    def _launch(", 1),
            (
                "self.native = self.copies",
                "self.native = self.rebindings = self.copies",
                1,
            ),
            ("tuple(x._version for x in stored)", "signature(*stored)", 1),
            (
                "torch.cuda.current_stream(self.device).cuda_stream == self.stream,",
                "torch.cuda.current_device() == self.device.index\n"
                "                and not torch.cuda.is_current_stream_capturing()\n"
                "                and torch.cuda.current_stream(self.device)"
                ".cuda_stream == self.stream,",
                1,
            ),
            (OLD, NEW, 1),
            (
                "copy_count=self.copies,",
                "copy_count=self.copies,\n"
                "                storage_rebindings=self.rebindings,",
                1,
            ),
        ],
        TIMING,
    )
    tpf_slot60.rewrite(
        folder / "rerun.py", BASE, [(skip.TIMING, TIMING, 2)], PINS["rerun.py"]
    )
    count = 'copies=sum(c["copy_count"] for c in checks),'
    tpf_slot60.rewrite(
        folder / "suite.py",
        SUITE,
        [
            (
                count,
                count + "\n                storage_rebindings="
                'sum(c["storage_rebindings"] for c in checks),',
                1,
            )
        ],
        PINS["suite.py"],
    )
    pins(folder)
    return folder


def _read(path, digest):
    require(digest and path.is_file() and not path.is_symlink())
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest)
    return json.loads(raw, object_pairs_hook=unique)


def prior(root=skip.cost.ROOT):
    trial = _read(root / MICRO, MICRO_SHA256)
    live = _read(root / ALIAS, ALIAS_SHA256)
    skip.prior(root)
    with tempfile.TemporaryDirectory() as tmp:
        micro.validate(micro.stage(Path(tmp) / "micro"), trial, 9674)
        require(trial["timings"]["screen_passed"] is True)
        proof = alias.stage(Path(tmp) / "live")
        require(alias.collect(proof, live["per_rank_update"], 9675) == live)


def emit(folder):
    pins(folder)
    require(rerun.sha(rerun.HERE / "phase_energy.py") == ENERGY)
    return skip.emit(folder)


def validate_sources(expected_pins, data, job):
    require(
        type(job) is int
        and job > 9675
        and type(data) is dict
        and data.keys() == {"sources", "proof"}
        and data["sources"] == expected_pins == PINS
    )
    proof = data["proof"]
    require(
        proof["job"] == job
        and proof["nodes"] == 1
        and "receiver" not in proof
        and phase_followup.numeric(
            {k: v for k, v in proof.items() if k != "core_sha256"}
        )
    )
    phase_report.validate(proof)
    rows = proof["slot_memory"]
    require(type(rows) is list and len(rows) == 8)
    memory = {
        "min_free_bytes",
        "min_reduction_free_bytes",
        "min_flat_free_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    for rank, row in enumerate(rows):
        expected = dict(
            rank=rank,
            updates=44,
            retained_bytes=60 * 297 * 2**20,
            restored=44 * 60,
            copies=0,
            storage_rebindings=44 * 60 * 3,
            native=110 * 60,
            reductions=132,
            attention_samples=132,
            reduction_samples=264,
            retries=0,
            ooms=0,
        )
        require(
            type(row) is dict
            and row.keys() == expected.keys() | memory
            and all(type(v) is int for v in row.values())
            and all(row[k] == v for k, v in expected.items())
            and 81 * 2**30
            >= row["min_flat_free_bytes"]
            >= row["min_reduction_free_bytes"]
            >= 8 * 2**30
            and 81 * 2**30 >= row["min_free_bytes"] >= 8 * 2**30
            and row["retained_bytes"]
            <= row["peak_allocated_bytes"]
            <= row["peak_reserved_bytes"]
            <= 73 * 2**30
        )
    return data


def collect(folder, data, job):
    return validate_sources(pins(folder), data, job)


def run(folder, node, action):
    require(
        re.fullmatch("worker-([0-9]|10)", node or "")
        and action in ("dry", "check", "submit")
    )
    pins(folder)
    command = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        *tpf_slot60.PROBES["window"],
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        node,
    ]
    if action != "dry":
        prior()
        command.append("--" + action)
    subprocess.run(command, cwd=folder.parents[2], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    group.add_argument("--emit", action="store_true")
    group.add_argument("--collect", "--validate", type=int)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "trial")
        if args.emit or args.collect is not None:
            if args.node:
                cli.error("No worker expected offline")
            if args.emit:
                print(emit(folder))
            else:
                data = json.load(sys.stdin, object_pairs_hook=unique)
                result = collect(folder, data, args.collect)
                print(json.dumps(result, indent=2, allow_nan=False))
            return
        run(
            folder,
            args.node,
            "check" if args.check else "submit" if args.submit else "dry",
        )


if __name__ == "__main__":
    main()
