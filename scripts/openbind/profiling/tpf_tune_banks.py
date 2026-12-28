"""Replay the 768-token SR backward with a wider shared dBias scratch row.

Use the original 9074 harness and a private, temporary copy of the pinned
TPF source. The only CUDA change is the pitch of the FP32 pair sums. For
fixed column, half and pair, the bank index (up to a constant) is
(2 * (lane % 4) * pitch + lane // 4) % 32. Actual contention needs profiling.
"""

import argparse
import hashlib
import json
import signal
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_tune_sr as sr

CAPTURE = "db4f4dd51ee6a700971a9a02d51a229f767140e712bd7c93ff676feb486312b6"
BANKS = "813e89ea402699ea971c3bb81333bc6eb64edb6c5b4d8e738430acb8e998af39"
ORIGINAL = b"constexpr int kSrTreeStride = kSrKeyBlock + 1;"
PADDED = (
    b"// Modified locally for the OF3 replay. Pad FP32 SR pair sums to 68 words.\n"
    b"constexpr int kSrTreeStride = kSrKeyBlock + 4;"
)


def transform(source):
    if hashlib.sha256(source).hexdigest() != sr.STOCK or source.count(ORIGINAL) != 1:
        raise ValueError("Unexpected TPF source")
    changed = source.replace(ORIGINAL, PADDED, 1)
    if hashlib.sha256(changed).hexdigest() != BANKS:
        raise ValueError("Unexpected scratch layout change")
    return changed


def _rename(data):
    """Translate the original harness's third arm into its actual treatment."""
    data["sr_dispatch_verified"] = ["wheel", "stock", "banks"]
    build = data["build"]
    for key in ("source_sha256", "binary_sha256"):
        build[key]["banks"] = build[key].pop("bounded")
    if "profile" in data:
        if data["profile"] == "bounded":
            data["profile"] = "banks"
        return
    timings = data["timings"]
    timings["orders"] = [
        ["banks" if arm == "bounded" else arm for arm in order]
        for order in timings["orders"]
    ]
    for key in ("samples_ms", "median_ms"):
        timings[key]["banks"] = timings[key].pop("bounded")
    ratios = timings["median_paired_speedup"]
    for other in ("wheel", "stock"):
        ratios[f"banks_vs_{other}"] = ratios.pop(f"bounded_vs_{other}")


def run(torch, case, folder, profile=None):
    if (
        case["step"] != 236
        or case["args"][0].shape != (1, 768, 4, 768, 32)
        or profile not in (None, "stock", "banks")
    ):
        raise ValueError("Expected the 768-token capture and a known SR variant")
    before = torch.get_rng_state(), torch.cuda.get_rng_state()
    # Keep the wheel, stock rebuild, dispatch check and timing order unchanged.
    # Replace the original candidate transform entirely. Never stack both edits.
    with patch.multiple(sr, transform=transform, BOUNDED=BANKS):
        data = sr.run(case, folder, "bounded" if profile == "banks" else profile)
    after = torch.get_rng_state(), torch.cuda.get_rng_state()
    if not all(torch.equal(a, b) for a, b in zip(before, after, strict=True)):
        raise ValueError("Replay changed CPU or CUDA RNG state")
    if (
        data["build"]["source_sha256"] != dict(stock=sr.STOCK, bounded=BANKS)
        or data["build"]["binary_sha256"]["wheel"] != sr.WHEEL
        or data["sr_dispatch_verified"] != sr.ARMS
        or data["exact_bitwise_parity"] != sr.LABELS
    ):
        raise ValueError("Unexpected SR build or missing parity evidence")
    _rename(data)
    return dict(**data, rng_unchanged=True, scratch_words=[65, 68])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--profile", choices=("stock", "banks"))
    args = parser.parse_args()
    signal.alarm(540)
    try:
        import torch

        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        if (
            torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (9, 0)
            or torch.cuda.get_device_name() != "NVIDIA H100 80GB HBM3"
            or torch.__version__ != "2.10.0+cu128"
        ):
            raise ValueError("Use the qualified H100 runtime")
        torch.set_float32_matmul_precision("high")
        with args.capture.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != CAPTURE:
                raise ValueError("Expected the verified capture from job 8138")
            stream.seek(0)
            case = torch.load(stream, weights_only=True, map_location="cuda:0")
        with tempfile.TemporaryDirectory() as scratch:
            data = run(torch, case, Path(scratch).resolve(), args.profile)
        print(json.dumps(dict(input_sha256=digest, **data), allow_nan=False))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
