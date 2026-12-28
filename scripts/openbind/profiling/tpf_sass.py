"""Inspect the installed TurboPairFormer wheel offline without importing it."""

# Markdown paragraphs use one line each.
# ruff: noqa: E501
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from importlib.metadata import distribution
from pathlib import Path

OPS = ("HGMMA", "HMMA", "UTMALDG", "LDGSTS", "QGMMA")
FAMILIES = {
    "triangle_forward_tma": "Forward with TMA",
    "triangle_forward": "Forward fallback",
    "sr_leaf": "Single-reconstruction backward",
    "dq_dbias_leaf": "Split dQ/dBias",
    "dq_dbias_wg": "Split dQ/dBias warpgroup",
    "triangle_dkdv": "Split dK/dV",
    "triangle_dkdv_delta_true": "Split dK/dV with extra delta",
}
# Tie the manual source interpretation to one specific build and its file digests.
REVIEWED = "0eaa39cd5e5b5131d09e391842f9e2d94f280cec1db2650987101fe5204e0921"


def verify_package(package):
    manifest = (package / "_build_manifest.json").read_bytes()
    data = json.loads(manifest)
    if data["target"]["cuda_arch"] != "sm_90a" or not data["extensions"]:
        raise ValueError("Expected a TurboPairFormer sm_90a build")

    def checked(relative, digest):
        path = (package.parent / relative).resolve()
        if not path.is_relative_to(package.resolve()):
            raise ValueError("Manifest path outside package")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Manifest checksum mismatch for {path.name}")
        return path

    for relative, digest in data["sources"].items():
        if relative.startswith("turbopairformer/"):
            checked(relative, digest)
    binaries = {}
    for key, entry in sorted(data["extensions"].items()):
        path = checked(entry["filename"], entry["sha256"])
        if path.parent != package.resolve() / "_ext" or path.suffix != ".so":
            raise ValueError("Unexpected extension file")
        binaries[key.removeprefix("turbopairformer_")] = path
    paths = set(binaries.values())
    if len(paths) != len(data["extensions"]) or paths != set(
        (package.resolve() / "_ext").glob("*.so")
    ):
        raise ValueError("Wheel and extension list disagree")
    return hashlib.sha256(manifest).hexdigest(), binaries


def parse_sass(dump, usage):
    """Match every entry to its resource record and count static opcode sites."""
    if set(re.findall(r"(?m)^arch\s*=\s*(\S+)", dump)) != {"sm_90a"}:
        raise ValueError("Unexpected or missing architecture")
    regs = dict(re.findall(r"Function (\S+):\s+REG:(\d+)", usage))
    entries = {}
    address = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s*")
    opcode = re.compile(r"(?:@!?\w+\s+)?([A-Z][A-Z0-9_]*)(?:[.\s;])")
    counts = None
    for line in dump.splitlines():
        if line.lstrip().startswith("Function :"):
            name = line.split(":", 1)[1].strip()
            if name in entries or name not in regs:
                raise ValueError("Duplicate function or missing resource record")
            counts = Counter()
            entries[name] = counts
            offset = 0
        elif match := address.match(line):
            op = opcode.match(line, match.end())
            if counts is None or int(match[1], 16) != offset or not op:
                raise ValueError("Malformed SASS instruction or address gap")
            counts[op[1]] += 1
            offset += 16
    if not entries or entries.keys() != regs.keys() or not all(entries.values()):
        raise ValueError("Incomplete disassembly")
    return [
        dict(
            family32=next(
                (
                    family
                    for family in FAMILIES
                    if f"turbopairformer_{family}_kernelILi32E" in name
                ),
                None,
            ),
            registers=int(regs[name]),
            symbol_sha256=hashlib.sha256(name.encode()).hexdigest(),
            **{op: counts[op] for op in OPS},
        )
        for name, counts in entries.items()
    ]


def scan(package, tool):
    digest, binaries = verify_package(package)

    def run(*args):
        return subprocess.check_output([tool, *args], text=True, timeout=300)

    version = re.search(r"release [\d.]+, (V[\d.]+)", run("--version"))
    if not version:
        raise ValueError("Cannot identify cuobjdump version")
    modules = {}
    for key, binary in binaries.items():
        modules[key] = parse_sass(
            run("--dump-sass", binary), run("--dump-resource-usage", binary)
        )
    return dict(manifest_sha256=digest, cuobjdump=version[1], modules=modules)


def span(rows, field):
    values = [row[field] for row in rows]
    lo, hi = min(values), max(values)
    return str(lo) if lo == hi else f"{lo}–{hi}"


def render(audit):
    entries = []
    modules = []
    for key, rows in audit["modules"].items():
        entries.extend(rows)
        coverage = " | ".join(str(sum(r[op] > 0 for r in rows)) for op in OPS)
        modules.append(f"| {key} | {len(rows)} | {coverage} |")
    variants = []
    for family, label in FAMILIES.items():
        rows = [k for k in entries if k["family32"] == family]
        if rows:
            sites = " | ".join(span(rows, op) for op in OPS)
            variants.append(
                f"| {label} | {len(rows)} | {span(rows, 'registers')} | {sites} |"
            )
    columns = " | ".join(OPS)
    text = f"""# TurboPairFormer on Hopper · static instruction audit

The local sm_90a build contains **{len(entries)} device functions** in {len(modules)} extensions. The table counts functions containing at least one instruction in each column. Columns can overlap.

| Extension | Functions | {columns} |
|---|---:|---:|---:|---:|---:|---:|
{"\n".join(modules)}

HGMMA denotes warpgroup matrix operations, HMMA warp-level matrix operations, UTMALDG tensor memory loads, LDGSTS global-to-shared copies and QGMMA FP8 warpgroup matrix operations. See [NVIDIA's instruction reference](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html).

## Compiled width 32

The [OF3 PairFormer](../../../openfold3/projects/of3_all_atom/config/model_config.py#L293-L306) uses four heads of width 32. The table selects known attention families with a first integer template argument of 32. Each range gives the minimum and maximum across specializations. Registers are per thread. Instruction counts refer to static sites in one function. Loops, branches and differing matrix tile sizes prevent converting these counts to executed operations or utilization.

| Family | Variants | Registers | {columns} |
|---|---:|---:|---:|---:|---:|---:|---:|
{"\n".join(variants)}
"""
    if audit["manifest_sha256"] == REVIEWED:
        text += """
## Expected dispatch in 0.1.3.post1

**The main width-32 attention path already contains warpgroup matrix operations in both directions.** The most useful next measurement is the single-reconstruction backward pass, which uses LDGSTS staging. Check whether staging or gradient reduction limits the step before investing in TMA changes.

- In the wheel's `turbopairformer_triangle_forward.cu` (1492–1505, 1823–1856), supported BF16 inputs with width 32 and a valid plane count enter the TMA variant. At local batch one, four heads and 384–768 outer positions, the plane count fits. Bias alignment determines whether the bias also uses TMA.
- In `_triangle_attention.py` (316–343) the public autograd path computes delta and requests single-reconstruction backward. See `turbopairformer_triangle_dq_dbias.cu` (1196–1284, 2415–2436). Some separate split dK/dV variants contain TMA loads. Their presence cannot establish TMA execution in public backward.
- In `_trimul.py` (247–249, 342–362) multiplication also calls PyTorch matrix operations. Their library kernels are outside these five extensions. The scan also excludes the OF3 projections surrounding [the attention adapter](../../../scripts/openbind/turbo.py#L37-L45).

The [first-batch dispatch counts](../turbopairformer.md) measure calls to the provider and fallbacks. To verify the executed variants, compare wheel hashes with the training runtime, trace the provider on matched 384 and 640 inputs and identify the actual kernel symbols. Collect executed instruction counts, warp stalls, register usage, L2 traffic and elapsed time on those shapes. No live GPU evidence is inferred from this scan.
"""
    return (
        text
        + f"""
## Reproduction

Run `python3 -B scripts/openbind/profiling/tpf_sass.py` in an environment with the wheel and NVIDIA cuobjdump. Alternatively pass `--package "$TPF_PACKAGE" --cuobjdump "$CUOBJDUMP"`, where the package directory contains `_build_manifest.json` and `_ext`. Use `--json` for per-function symbol hashes, register counts and static instruction counts.

The scanner checks the wheel's packaged source and extension hashes against its own manifest, then reconciles the disassembly with the resource records. The manifest SHA-256 was `{audit["manifest_sha256"]}`. The disassembler was cuobjdump {audit["cuobjdump"]}.
"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", type=Path, help="Installed turbopairformer directory"
    )
    parser.add_argument("--cuobjdump", type=Path)
    parser.add_argument(
        "--json", action="store_true", help="Print per-function evidence"
    )
    args = parser.parse_args()
    package = args.package or Path(
        distribution("turbopairformer").locate_file("turbopairformer")
    )
    tool = args.cuobjdump or shutil.which("cuobjdump")
    if not tool:
        parser.error("Provide --cuobjdump or put NVIDIA cuobjdump on PATH")
    audit = scan(package.resolve(), tool)
    print(
        json.dumps(audit, indent=2) if args.json else render(audit),
        end="\n" if args.json else "",
    )
