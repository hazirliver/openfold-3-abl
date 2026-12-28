"""Private prebuild of the two 9553 extensions for subsequent rank imports.

Export OF3_TPF_JOINT pointing at an empty, owner-only scratch directory.
First run as a module on one H100 to establish the two CUDA text hashes.
For the smoke, use a fresh directory and --expect FORWARD BACKWARD.
Remove that directory after the last rank exits. Nothing is installed.

nvcc embeds process-specific names even with identical compiler inputs.
9553 recorded whole ELF hashes and selected machine counters, but no raw
instruction hashes. Require two independent identical builds of all CUDA
text plus the original counters. Pin each published ELF privately as well.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import signal
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint as joint

sr, pv, dkv = joint.sr, joint.pv, joint.dkv
require = joint.require
KEYS = {"forward": "pv", "backward": "joint"}
ENTRIES = dict(forward=pv.cache.ENTRY, backward=sr.ENTRY)
SYMBOLS = dict(forward=pv.SYMBOL, backward=joint.STATS_SYMBOL)
TOOLS = dict(nvcc="13.0.88", cuobjdump="13.0.85")
SOURCE = dict(forward=pv.variant.VARIANT, backward=joint.stats.VARIANT)
HISTORICAL = dict(
    forward="61ab99ffb83d784f897e8b9b945a7e1dd93f0c975479ffc0dc01e5d781e651a8",
    backward="f516c1e1db48d1a9be89961a0b807bd1fef8b5f047e07c06a0830d882ba8a072",
)
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
NAMES = {k: f"_of3_sr_{k}_{v}" for k, v in KEYS.items()}


def _label(name):
    """Ignore only nvcc's anonymous-namespace tags for these two source files."""
    return re.sub(
        rb"^([.]text[.]_ZN\d+_GLOBAL__N__)[0-9a-f]{8}"
        rb"(_(?:35_turbopairformer_triangle_forward|36_turbopairformer_triangle_dq_dbias)_cu_)"
        rb"[0-9a-f]{8}(?=\d)",
        rb"\g<1>00000000\g<2>00000000",
        name,
    )


def text_digest(image, symbol, *, audit=None):
    """Hash every instruction byte, keyed by a unique compiler-independent label."""
    require(image[:6] == b"\x7fELF\x02\x01" and image[18:20] == b"\xbe\x00")
    table, width, count, strings = struct.unpack_from("<Q10xHHH", image, 40)
    require(width == 64 and 0 < strings < count and table + count * 64 <= len(image))

    def section(i):
        return struct.unpack_from("<IIQ8xQQ", image, table + i * width)

    _, kind, _, offset, size = section(strings)
    require(kind == 3 and offset + size <= len(image))
    names = image[offset : offset + size]
    text = {}
    for i in range(count):
        start, kind, flags, offset, size = section(i)
        if flags & 4 and size:
            raw = names[start : names.index(b"\0", start)]
            name = _label(raw)
            require(
                kind == 1
                and name.startswith(b".text.")
                and name not in text
                and size % 16 == 0
                and offset + size <= len(image)
            )
            text[name] = image[offset : offset + size]
            if audit is not None:
                audit[name] = (raw, hashlib.sha256(text[name]).digest())
    require(sum(symbol.encode() in name for name in text) == 1)
    digest = hashlib.sha256()
    for name, block in sorted(text.items()):
        digest.update(struct.pack("<QQ", len(name), len(block)))
        digest.update(name)
        digest.update(block)
    return digest.hexdigest()


def _hashes(values):
    require(
        type(values) is dict
        and values.keys() == KEYS.keys()
        and all(
            type(v) is str and re.fullmatch("[a-f0-9]{64}", v) for v in values.values()
        )
        and len(set(values.values())) == 2
    )


def validate(row, expected=None):
    """Verify a public build receipt. Supply the independent smoke pins if set."""
    _hashes(row["text_sha256"])
    machine = row["machine"]
    require(type(machine) is dict and machine.keys() == KEYS.keys())
    for k, arm in KEYS.items():
        joint.verify_machine(k, arm, machine[k])
        require(machine[k]["registers"] == (93 if k == "forward" else 128))
        if k == "backward":
            require(
                all(
                    machine[k][f] == 0
                    for f in (
                        "stack_bytes",
                        "local_stores",
                        "local_loads",
                        "spill_store_bytes",
                        "spill_load_bytes",
                    )
                )
            )
    matches = row["matching_9553_elf"]
    require(
        type(matches) is dict
        and matches.keys() == KEYS.keys()
        and all(type(n) is int and 0 <= n <= 2 for n in matches.values())
    )
    if expected is not None:
        _hashes(expected)
        require(expected == row["text_sha256"])
    wanted = dict(
        version=1,
        job=9553,
        arch="sm_90a",
        copies=2,
        tools=TOOLS,
        source_sha256=SOURCE,
        machine=machine,
        matching_9553_elf=matches,
        text_sha256=row["text_sha256"],
        replica_sha256=row["text_sha256"],
        pinned=int(expected is not None),
    )
    require(json.dumps(row, sort_keys=True) == json.dumps(wanted, sort_keys=True))
    return row


def _private(folder):
    root = Path(folder if folder is not None else os.environ["OF3_TPF_JOINT"])
    require(root.is_absolute() and root.resolve() == root and root.is_dir())
    info = root.stat()
    require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)
    return root


def _sources():
    """Check the installed AOT wheel directly, without invoking any JIT loader."""
    package = "turbopairformer"
    base = Path(importlib.util.find_spec(package).origin).parent
    require(importlib.metadata.version(package) == joint.PROTOCOL["tpf"])
    pins = pv.cache.PINS
    require(sr.digest(base / "_triangle_attention.py") == pins["adapter"])
    require(sr.digest(base / "triangle_dq_dbias.py") == dkv.ADAPTER)
    for k, stem in (
        ("forward", "forward"),
        ("backward", "dq_dbias"),
        ("delta", "delta"),
    ):
        binary = base / "_ext" / f"_turbopairformer_{stem}_sm90a{SUFFIX}"
        require(sr.digest(binary) == pins[k])
    sources = {
        "forward": (pv.SOURCE, pv.variant.transform((base / pv.SOURCE).read_bytes())),
        "backward": (sr.SOURCE, joint.stats.transform((base / sr.SOURCE).read_bytes())),
    }
    require(
        {k: hashlib.sha256(v).hexdigest() for k, (_, v) in sources.items()} == SOURCE
    )
    return sources


def _compile(torch, driver, root, direction, source):
    """Reuse the exact 9553 command, launching it again in independent scratch."""
    name, data = source
    stem = f"{direction}_{KEYS[direction]}"
    binaries, texts, sections = [], [], []
    for i in range(2):
        folder = root / f"{stem}_{i}"
        folder.mkdir(mode=0o700)
        binary = folder / (NAMES[direction] + SUFFIX)
        with tempfile.TemporaryFile(mode="w+", dir=root) as log:
            if i == 0:
                with (
                    patch.multiple(sr, SOURCE=name, ENTRY=ENTRIES[direction]),
                    patch.object(sr, "subprocess", wraps=subprocess) as compiler,
                    redirect_stderr(log),
                ):
                    module = sr.compile_module(folder, stem, data, torch)
                require(
                    compiler.run.call_count == 1 and Path(module.__file__) == binary
                )
                (command,) = compiler.run.call_args.args
            else:
                (folder / name).write_bytes(data)
                subprocess.run(command, cwd=folder, stdout=log, stderr=log, check=True)
            log.seek(0)
            row = joint.inspect_binary(
                driver, folder, str(binary), direction, KEYS[direction], log.read()
            )
        if i == 0:
            machine = row
        require(row == machine)
        (cubin,) = folder.glob("*.cubin")
        sections.append({})
        texts.append(
            text_digest(cubin.read_bytes(), SYMBOLS[direction], audit=sections[-1])
        )
        binaries.append(binary)
    a, b = sections
    shared = a.keys() & b.keys()
    print(
        "Sections",
        direction,
        len(a),
        len(b),
        len(shared),
        sum(a[k][0] != b[k][0] for k in shared),
        sum(a[k][1] != b[k][1] for k in shared),
        int(sorted(x[1] for x in a.values()) == sorted(x[1] for x in b.values())),
        file=sys.stderr,
        flush=True,
    )
    return binaries, texts, machine


def build(folder=None, expected=None):
    root = _private(folder)
    require(not any(root.iterdir()))
    if expected is not None:
        _hashes(expected)
    import torch

    require(torch.__version__ == joint.PROTOCOL["torch"])
    torch.cuda.set_device(0)
    require(torch.cuda.get_device_capability() == (9, 0))
    require(torch.cuda.get_device_name() == joint.PROTOCOL["gpu"])
    torch.empty(1, device="cuda")
    tools = {}
    for k, path in (("nvcc", sr.NVCC), ("cuobjdump", dkv.TOOL)):
        version = subprocess.check_output([path, "--version"], text=True, timeout=20)
        tools[k] = re.search(r"\bV(\d+\.\d+\.\d+)\b", version)[1]
    require(tools == TOOLS)
    driver = ctypes.CDLL("libcuda.so.1")
    with tempfile.TemporaryDirectory(dir=root) as work:
        row = dict(
            version=1,
            job=9553,
            arch="sm_90a",
            copies=2,
            tools=tools,
            source_sha256=SOURCE,
            pinned=int(expected is not None),
            machine={},
            matching_9553_elf={},
            text_sha256={},
            replica_sha256={},
        )
        files, hashes = {}, {}
        for k, source in _sources().items():
            binaries, texts, row["machine"][k] = _compile(
                torch, driver, Path(work), k, source
            )
            row["text_sha256"][k], row["replica_sha256"][k] = texts
            require(texts[0] == texts[1])
            digests = list(map(sr.digest, binaries))
            row["matching_9553_elf"][k] = digests.count(HISTORICAL[k])
            files[k], hashes[k] = binaries[0], digests[0]
        validate(row, expected)
        for binary in files.values():
            binary.chmod(0o400)
            binary.rename(root / binary.name)
    manifest = root / "build.json"
    with manifest.open("x") as stream:
        json.dump(dict(receipt=row, binary_sha256=hashes), stream, allow_nan=False)
    manifest.chmod(0o400)
    return row


def load(folder=None, *, require_pinned=True):
    """Recheck both private binaries before importing either on a trainer rank."""
    root = _private(folder)
    files = {k: root / (name + SUFFIX) for k, name in NAMES.items()}
    manifest = root / "build.json"
    require(set(root.iterdir()) == {manifest, *files.values()})
    for path in (manifest, *files.values()):
        info = path.lstat()
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o400
        )
    data = json.loads(manifest.read_bytes())
    require(data.keys() == {"receipt", "binary_sha256"})
    row = data["receipt"]
    require(type(require_pinned) is bool and (not require_pinned or row["pinned"] == 1))
    validate(row, row["text_sha256"] if row["pinned"] else None)
    _hashes(data["binary_sha256"])
    require({k: sr.digest(p) for k, p in files.items()} == data["binary_sha256"])
    _sources()
    modules = []
    for k, path in files.items():
        spec = importlib.util.spec_from_file_location(NAMES[k], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        require(Path(module.__file__) == path and callable(getattr(module, ENTRIES[k])))
        modules.append(module)
    return tuple(modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", nargs=2, metavar=("FORWARD", "BACKWARD"))
    args = parser.parse_args()
    os.umask(0o077)
    signal.alarm(900)
    pins = dict(zip(KEYS, args.expect, strict=True)) if args.expect else None
    print(json.dumps(build(expected=pins), allow_nan=False, separators=(",", ":")))
