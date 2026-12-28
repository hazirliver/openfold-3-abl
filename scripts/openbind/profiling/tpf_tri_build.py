"""Build the two 9708 projection extensions only in private H100 scratch.

Set OF3_TPF_TRI to an empty absolute directory with mode 0700. Run this
module once to establish the two CUDA instruction digests. Repeat in fresh
scratch with --expect INPUT OUTPUT before live ranks call load(). No sources,
build logs, binaries or kernel names are exported in the public receipt.
"""

import argparse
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
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_trimul_joint as joint

out, sr = joint.out, joint.sr
KEYS = dict(input="input", output="wide")
ENTRIES = dict(input="trimul_in_fwd", output=out.ENTRY)
VARIANTS = dict(input=joint.entry, output=out.variant)
SOURCE = {k: v.VARIANT for k, v in VARIANTS.items()}
NAMES = {k: f"_of3_sr_{v}" for k, v in KEYS.items()}
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
TOOLS = dict(nvcc="13.0.88", cuobjdump="13.0.85")
REFERENCE = "01de9588256d86c0f1eb53920e1b4c8c0a647e3d6aa9d3a91a2d0a02ba040b4b"
HISTORICAL = dict(
    input="04dd47a6030c7765def65ee2ada8a3aa72be3e259afabe8cda50ed6202beb478",
    output="eaa223886ede364e0ae7ea6df6f767ef0a1c900e98c94b638baed10548683f1d",
)
_ZERO = dict(stack=0, local=0, static_shared=1024, LDL=0, STL=0, HGMMA=0)
MACHINE = dict(
    input=dict(_ZERO, registers=128, HMMA=160, LDGSTS=0),
    output=dict(_ZERO, registers=125, HMMA=128, LDGSTS=2),
)


def require(ok):
    if not ok:
        raise ValueError("Invalid private triangle projection build")


def _canonical(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True)


def reference(data):
    """Bind the archived result locally, without staging training data on a rank."""
    require(hashlib.sha256(_canonical(data).encode()).hexdigest() == REFERENCE)
    row = data.copy()
    require(row.pop("job_id") == 9708 and row.pop("experiment") == "tpf-trimul-joint")
    row.pop("manifest_sha256")
    joint.validate(row)
    require(row["eligible"] and row["tools"] == TOOLS)
    for role, arm in KEYS.items():
        require(
            row["sources"][arm] == SOURCE[role]
            and row["binary_sha256"][arm] == HISTORICAL[role]
            and row[f"{role}_machine"][arm] == MACHINE[role]
        )
    return data


def _hashes(values):
    require(
        type(values) is dict
        and values.keys() == KEYS.keys()
        and all(
            type(x) is str and re.fullmatch("[0-9a-f]{64}", x) for x in values.values()
        )
        and len(set(values.values())) == 2
    )


def _receipt(texts, matches, pinned):
    return dict(
        version=1,
        source_job=9708,
        reference_sha256=REFERENCE,
        crop=768,
        arch="sm_90a",
        copies=2,
        tools=TOOLS.copy(),
        source_sha256=SOURCE.copy(),
        machine={k: v.copy() for k, v in MACHINE.items()},
        matching_9708_elf=matches,
        text_sha256=texts,
        replica_sha256=texts.copy(),
        pinned=int(pinned),
    )


def validate(row, expected=None):
    """Check a sanitized receipt, optionally against independent CUDA text pins."""
    require(type(row) is dict)
    texts, matches = row.get("text_sha256"), row.get("matching_9708_elf")
    _hashes(texts)
    require(
        type(matches) is dict
        and matches.keys() == KEYS.keys()
        and all(type(n) is int and 0 <= n <= 2 for n in matches.values())
    )
    if expected is not None:
        _hashes(expected)
        require(texts == expected)
    require(
        _canonical(row) == _canonical(_receipt(texts, matches, expected is not None))
    )
    return row


def _digest(sections, kernel):
    require(len(sections) == 11 and sum(kernel.encode() in k for k in sections) == 1)
    h = hashlib.sha256()
    for name, code in sorted(sections.items()):
        h.update(struct.pack("<QQ", len(name), len(code)))
        h.update(name)
        h.update(code)
    return h.hexdigest()


def text_digest(dump, kernel):
    """Hash both 64-bit halves of every SM90a instruction, ordered by function.

    All 11 trimul kernels have global names. Ignore ELF metadata, disassembly
    spelling and function order. No anonymous-namespace substitution is needed.
    """
    require(re.findall(r"(?m)^arch\s*=\s*(\S+)", dump) == ["sm_90a"])
    parts = re.split(r"(?m)^\s*Function : (\S+)\s*$", dump)
    names = parts[1::2]
    require(len(names) == len(set(names)) == 11)
    require(sum(kernel in name for name in names) == 1)
    sections = {}
    for name, body in zip(names, parts[2::2], strict=True):
        pcs = re.findall(r"(?m)^\s*/\*([0-9a-fA-F]+)\*/", body)
        words = re.findall(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/", body)
        require(
            pcs
            and len(words) == 2 * len(pcs)
            and all(int(pc, 16) == 16 * n for n, pc in enumerate(pcs))
        )
        sections[name.encode()] = b"".join(
            struct.pack("<Q", int(word, 16)) for word in words
        )
    return _digest(sections, kernel)


def binary_text(image, kernel):
    """Read every executable section directly, independently of SASS formatting."""
    require(image[:6] == b"\x7fELF\x02\x01" and image[18:20] == b"\xbe\x00")
    table, width, count, strings = struct.unpack_from("<Q10xHHH", image, 40)
    require(width == 64 and 0 < strings < count and table + count * width <= len(image))

    def section(i):
        start, kind, flags, offset, size = struct.unpack_from(
            "<IIQ8xQQ", image, table + i * width
        )
        return start, kind, flags, offset, size

    _, kind, _, offset, size = section(strings)
    require(kind == 3 and offset + size <= len(image))
    labels = image[offset : offset + size]
    sections = {}
    for i in range(count):
        start, kind, flags, offset, size = section(i)
        if flags & 4 and size:
            label = labels[start : labels.index(b"\0", start)]
            name = label.removeprefix(b".text.")
            require(
                kind == 1
                and label != name
                and name
                and name not in sections
                and size % 16 == 0
                and offset + size <= len(image)
            )
            sections[name] = image[offset : offset + size]
    return _digest(sections, kernel)


def _extract(binary, kernel):
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [out.TOOL, "--extract-elf", "all", binary],
            check=True,
            cwd=scratch,
            timeout=60,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        (cubin,) = Path(scratch).iterdir()
        require(
            cubin.is_file()
            and not cubin.is_symlink()
            and cubin.name.endswith(".sm_90a.cubin")
        )
        return binary_text(cubin.read_bytes(), kernel)


def _inspect(binary, role):
    dump, usage = (
        subprocess.check_output(
            [out.TOOL, flag, binary], stderr=subprocess.DEVNULL, text=True, timeout=60
        )
        for flag in ("--dump-sass", "--dump-resource-usage")
    )
    kernel = VARIANTS[role].KERNEL
    with patch.object(out.variant, "KERNEL", kernel):
        require(out.machine(dump, usage, "wide") == MACHINE[role])
    return _extract(binary, kernel)


def _private(folder):
    root = Path(folder if folder is not None else os.environ.get("OF3_TPF_TRI", ""))
    require(root.is_absolute() and root.resolve() == root and root.is_dir())
    info = root.stat()
    require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)
    return root


def _sources():
    """Verify the installed AOT package before reading its translation unit."""
    package = "turbopairformer"
    require(importlib.metadata.version(package) == "0.1.3.post1")
    root = Path(importlib.util.find_spec(package).origin).parent
    so = root / "_ext" / ("_turbopairformer_trimul_sm90a" + SUFFIX)
    require(sr.digest(so) == out.WHEEL and sr.digest(root / "_trimul.py") == out.PYTHON)
    original = (root / out.CUDA).read_bytes().decode()
    return {k: v.apply(original).encode() for k, v in VARIANTS.items()}


def _device(torch):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    require(
        torch.__version__ == joint.PROTOCOL["torch"]
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == joint.PROTOCOL["gpu"]
        and props.multi_processor_count == 132
    )


def _version(tool):
    text = subprocess.check_output(
        [tool, "--version"], text=True, stderr=subprocess.DEVNULL, timeout=20
    )
    (version,) = re.findall(r"\bV(\d+\.\d+\.\d+)\b", text)
    return version


def _compile(torch, root, role, source):
    """Use 9708's exact first build command twice with independent working dirs."""
    require(hashlib.sha256(source).hexdigest() == SOURCE[role])
    commands = []

    def run(command, **kw):
        commands.append(command)
        return subprocess.run(command, timeout=180, **kw)

    copies, texts = [], []
    for i in range(2):
        folder = root / f"{role}_{i}"
        folder.mkdir(mode=0o700)
        binary = folder / (NAMES[role] + SUFFIX)
        with tempfile.TemporaryFile(mode="w+", dir=root) as log:
            if i == 0:
                with (
                    patch.multiple(
                        sr,
                        SOURCE=out.CUDA,
                        ENTRY=ENTRIES[role],
                        subprocess=SimpleNamespace(run=run),
                    ),
                    redirect_stderr(log),
                ):
                    module = sr.compile_module(folder, KEYS[role], source, torch)
                require(Path(module.__file__) == binary and len(commands) == 1)
            else:
                (folder / out.CUDA).write_bytes(source)
                run(commands[0], cwd=folder, stdout=log, stderr=log, check=True)
        copies.append(binary)
        texts.append(_inspect(binary, role))
        print("Checked triangle", role, i, texts[-1][:12], file=sys.stderr, flush=True)
    require(texts[0] == texts[1])
    hashes = [sr.digest(copy) for copy in copies]
    return copies[0], hashes[0], texts[0], hashes.count(HISTORICAL[role])


def build(folder=None, expected=None):
    root = _private(folder)
    require(not any(root.iterdir()))
    if expected is not None:
        _hashes(expected)
    import torch

    torch.cuda.set_device(0)
    _device(torch)
    require(dict(nvcc=_version(sr.NVCC), cuobjdump=_version(out.TOOL)) == TOOLS)
    files, hashes, texts, matches = {}, {}, {}, {}
    with tempfile.TemporaryDirectory(dir=root) as work:
        for k, source in _sources().items():
            files[k], hashes[k], texts[k], matches[k] = _compile(
                torch, Path(work), k, source
            )
        _hashes(hashes)
        row = validate(_receipt(texts, matches, expected is not None), expected)
        for file in files.values():
            file.chmod(0o400)
            file.rename(root / file.name)
    manifest = root / "build.json"
    with manifest.open("x") as stream:
        stream.write(_canonical(dict(receipt=row, binary_sha256=hashes)))
    manifest.chmod(0o400)
    return row


def _unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result))
    return result


def load(folder=None, *, expected=None, require_pinned=True):
    """Verify both artifacts before importing either, with no build on ranks."""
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
    data = json.loads(manifest.read_bytes(), object_pairs_hook=_unique)
    require(type(data) is dict and data.keys() == {"receipt", "binary_sha256"})
    row = data["receipt"]
    require(type(require_pinned) is bool and type(row) is dict)
    require(not require_pinned or row.get("pinned") == 1)
    if expected is None and row.get("pinned"):
        expected = row.get("text_sha256")
    validate(row, expected)
    _hashes(data["binary_sha256"])
    require({k: sr.digest(p) for k, p in files.items()} == data["binary_sha256"])
    import torch

    _device(torch)
    _sources()
    require(_version(out.TOOL) == TOOLS["cuobjdump"])
    require({k: _inspect(p, k) for k, p in files.items()} == row["text_sha256"])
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
    parser.add_argument("--expect", nargs=2, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    os.umask(0o077)
    signal.alarm(900)
    pins = dict(zip(KEYS, args.expect, strict=True)) if args.expect else None
    try:
        print(_canonical(build(expected=pins)))
    except Exception as exc:
        frame = exc.__traceback__
        markers = []
        while frame:
            if frame.tb_frame.f_globals.get("__file__") == __file__:
                markers.append(str(frame.tb_lineno))
            frame = frame.tb_next
        print(
            "Triangle build failed",
            type(exc).__name__,
            "/".join(markers),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
