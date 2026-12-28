"""One-H100 comparison using BF16 storage and stock FP32 backward.

Only the private probe and experiment label change from the 9689 protocol.
The grad arm denotes this mixed path. Keep the paired timing projection,
capture checks, and per-tensor relative errors comparable.
"""

import argparse
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import bias_norm_prepare as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "bias-norm-mixed"
MANIFEST = "69e5593c82e273c344d7f05c99e7cde23eb69130329e556d4837882fcf64f7b7"
PROBE = "53dafa5c5a77fc4c8049599c26e937cf62df4061c8a4f188673ed9206998fff7"
PINS = {
    "hopper_probe.sh": (
        "cf5c5a36cdae9c4a293709ba225c87291bdbb3342d43995671dc0e1458c1d370",
        3,
    ),
    "hopper.sbatch": (
        "92f4477caf8917695c4b1b7e60422aeabefaedaa6f1746e019a7d177f13bff5e",
        2,
    ),
    "hopper_checks.py": (
        "f30ed6d3b9131857f1e07a78948788ed848c9ad20ef94beb65045909a5628c47",
        2,
    ),
}


def mixed_norm(x, weight, bias, eps):
    """Fuse forward casts and regenerate the original statistics in backward."""
    import torch

    if hasattr(mixed_norm, "apply"):
        return mixed_norm.apply(x, weight, bias, eps)

    class Mixed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, eps):
            if not (
                x.dtype == torch.bfloat16
                and weight.dtype == bias.dtype == torch.float32
                and eps == 1e-5
            ):
                raise ValueError("Unexpected BF16 norm layout")
            with torch.amp.autocast(x.device.type, enabled=False):
                if x.device.type == "cpu":
                    # Exercise the wrapper on small CPU fixtures without Triton.
                    y = torch.native_layer_norm(x, (128,), weight, bias, eps)[0]
                else:
                    from scripts.openbind.profiling.pair_norm_bf16 import pair_norm_bf16

                    y = pair_norm_bf16(x, weight, bias, eps)
            ctx.save_for_backward(x, weight, bias)
            return y

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            x, weight, bias = ctx.saved_tensors
            with torch.amp.autocast(x.device.type, enabled=False):
                value = x.float()
                # Reuse this upcast in both calls. Release the FP32 normalized
                # value straight away. Only the original statistics are needed.
                out, mean, rstd = torch.native_layer_norm(
                    value, (128,), weight, bias, 1e-5
                )
                del out
                dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
                    dy.float(),
                    value,
                    (128,),
                    mean,
                    rstd,
                    weight,
                    bias,
                    ctx.needs_input_grad[:3],
                )
            return dx.bfloat16() if dx is not None else None, dw, db, None

    mixed_norm.apply = Mixed.apply
    return mixed_norm.apply(x, weight, bias, eps)


def stage(root):
    folder = base.stage(Path(root))
    for name, (digest, n) in PINS.items():
        replace(folder / name, digest, [("bias-norm", NAME, n)])
    replace(
        folder / "bias_norm_probe.py",
        PROBE,
        [
            (
                "def main(path):",
                inspect.getsource(mixed_norm) + "\n\ndef main(path):",
                1,
            ),
            (
                "    from scripts.openbind.profiling.pair_norm_grad "
                "import pair_norm_grad\n",
                "",
                1,
            ),
            ("**measure(case, pair_norm_grad)", "**measure(case, mixed_norm)", 1),
        ],
    )
    return folder


def validate(data, job):
    require(type(job) is int and job > 9693)
    base.probe.checks.expect(
        data,
        dict(
            experiment=NAME,
            job_id=job,
            capture_job=base.probe.CAPTURE,
            input_sha256=base.probe.DIGEST,
            crop=768,
            manifest_sha256=MANIFEST,
            records=[lambda value: bool(base.probe.validate(value))],
        ),
    )
    return data


def launch(folder, worker, submit):
    require(type(worker) is str and re.fullmatch(r"worker-([0-9]|10)", worker))
    cmd = ["bash", str(folder / "hopper_probe.sh"), "dry", NAME, "8181", worker]
    cwd = folder.parents[2]
    text = subprocess.check_output(cmd, cwd=cwd, text=True)
    require(
        text.splitlines() == [f"{MANIFEST}  hopper.sha256", f"dry {NAME} 8181 {worker}"]
    )
    print(text, end="", flush=True)
    if submit:
        cmd[2] = "submit"
        subprocess.run(cmd, cwd=cwd, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--validate", type=int)
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if bool(args.worker) == (args.emit or args.validate is not None):
        cli.error("Specify a worker for dry run or submission, no worker for reading")
    if args.validate is not None:
        result = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            folder = stage(Path(tmp) / "check")
            if args.emit:
                print((folder / "hopper_checks.py").read_text())
            else:
                launch(folder, args.worker, args.submit)
