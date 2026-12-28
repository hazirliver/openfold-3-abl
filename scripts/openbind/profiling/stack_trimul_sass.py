"""Audit the pinned SM90a triangle multiplication wheel without importing it.

The full-tile byte count is for local accumulator accesses in the output
projection. It makes no assumption about cache hits or physical HBM traffic.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import tpf_sass
else:
    import tpf_sass


BINARY = "ef60e0fdc3e88e20c1cc6b149ff5886a495b94e49f3faf146e83a973a5df8222"
SYMBOLS = {
    "input": "b6e614244f74ca8b77f6dd4dd2e9c273fca14381f6f4c84ca478b6e1ab281b10",
    "output": "e1db96b3321db1f80487b7f7acafdc2c7de5bfe847cc39d8671c5c1ab932f693",
    "gate": "112014cd9a26d6273fb565a739c8a2e6b8e36654e43add3909028e5152734014",
    "fold": "5c33383aa0c1f46c31b8807ed76aac335ac5f043449d1415c4630baed9912429",
}
# All normalized output instruction lines from cuobjdump V12.8.55, in order.
OUTPUT = "08c3964bf0b3318a8cea9cf2e4ad7d22dff1e02f8dd5d89217962469a44d2705"


def require(ok):
    if not ok:
        raise ValueError("Unexpected SM90a trimul disassembly or receipt")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _output_128(ops):
    # Instruction offsets only apply to this exact binary and control flow.
    require(digest("\n".join(ops).encode()) == OUTPUT)
    require(ops[0x7E00 // 16] == "@!P0 BRA P1, 0x86a0")

    def accesses(start, stop, pattern, width):
        section = ops[start // 16 : stop // 16]
        offsets = sorted(
            int(match[1], 16) for op in section if (match := re.fullmatch(pattern, op))
        )
        # Each pass must cover the same 64 FP32 accumulator values exactly.
        require(offsets == list(range(0x10, 0x110, width)))
        return len(offsets)

    slot = r"\[R1\+0x([0-9a-f]+)\]"
    zero = accesses(0x7CC0, 0x7E00, rf"STL\.128 {slot}, RZ", 16)
    # The C=H=128 branch skips the generic, dynamically indexed GEMM.
    write = accesses(0x86A0, 0x92C0, rf"STL\.128 {slot}, R\d+", 16)
    read = accesses(0x92C0, 0xCA60, rf"LDL\.64 R\d+, {slot}", 8)
    hmma = sum(
        op.startswith("HMMA.16816.F32.BF16 ") for op in ops[0x86A0 // 16 : 0x92C0 // 16]
    )
    size = (zero + write) * 16 + read * 8
    return dict(
        HMMA=hmma,
        zero_stl128=zero,
        write_stl128=write,
        read_ldl64=read,
        local_bytes_per_thread=size,
        rows_per_tile=128,
        threads=256,
        logical_local_bytes_768=768**2 // 128 * 256 * size,
    )


def validate(data):
    """Require the complete numeric receipt, including all four role bindings."""
    counts = {
        # registers, stack bytes, HMMA, LDGSTS, LDL, STL across each function
        "input": (128, 40, 460, 0, 3, 5),
        "output": (128, 272, 156, 2, 62, 61),
        "gate": (128, 64, 240, 12, 15, 10),
        "fold": (14, 0, 0, 0, 0, 0),
    }
    fields = ("registers", "stack", "HMMA", "LDGSTS", "LDL", "STL")
    expected = dict(
        manifest_sha256=tpf_sass.REVIEWED,
        binary_sha256=BINARY,
        symbols={
            k: dict(
                zip(fields, v, strict=True),
                symbol_sha256=SYMBOLS[k],
                HGMMA=0,
                UTMALDG=0,
                QGMMA=0,
            )
            for k, v in counts.items()
        },
        output_128=dict(
            HMMA=128,
            zero_stl128=16,
            write_stl128=16,
            read_ldl64=32,
            local_bytes_per_thread=768,
            rows_per_tile=128,
            threads=256,
            logical_local_bytes_768=864 * 2**20,
        ),
    )
    require(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True))
    return data


def inspect(package, tool):
    """Read a verified package directory and disassemble only its trimul extension."""
    package = Path(package)
    raw = (package / "_build_manifest.json").read_bytes()
    require(digest(raw) == tpf_sass.REVIEWED)
    manifest, binaries = tpf_sass.verify_package(package)
    so = binaries["trimul"]
    binary = digest(so.read_bytes())
    require(binary == BINARY)

    def run(arg):
        return subprocess.check_output([tool, arg, so], text=True, timeout=60)

    dump, usage = run("--dump-sass"), run("--dump-resource-usage")
    rows = tpf_sass.parse_sass(dump, usage)
    parts = re.split(r"(?m)^\s*Function : (\S+)\s*$", dump)
    stacks = dict(re.findall(r"Function (\S+):\s+REG:\d+\s+STACK:(\d+)", usage))
    require(len(rows) == len(stacks) == 11)
    require(usage.count("Function ") == 11 and len(parts) == 23)
    roles = {sha: name for name, sha in SYMBOLS.items()}
    symbols, output = {}, None
    for row, name, body in zip(rows, parts[1::2], parts[2::2], strict=True):
        sha = digest(name.encode())
        require(row["symbol_sha256"] == sha)
        if sha not in roles:
            continue
        role = roles[sha]
        require(role not in symbols)
        row.pop("family32")
        symbols[role] = dict(
            row,
            stack=int(stacks[name]),
            LDL=len(re.findall(r"\bLDL\b", body)),
            STL=len(re.findall(r"\bSTL\b", body)),
        )
        if role == "output":
            ops = [
                " ".join(line.split())
                for line in re.findall(r"(?m)^\s*/\*[0-9a-f]+\*/\s+(.+?)\s*;", body)
            ]
            output = _output_128(ops)
    return validate(
        dict(
            manifest_sha256=manifest,
            binary_sha256=binary,
            symbols=symbols,
            output_128=output,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--cuobjdump", required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.wheel, args.cuobjdump), sort_keys=True, indent=2))
