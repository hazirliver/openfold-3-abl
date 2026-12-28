"""Compare BF16 LayerNorm backward against the direct BF16 forward control."""

import json
import sys

import torch

from scripts.openbind.profiling.check_pair_norm import run, unpack


def main(path):
    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (9, 0) or "H100" not in (
        torch.cuda.get_device_name()
    ):
        raise ValueError("Expected H100")
    torch.set_float32_matmul_precision("high")
    from scripts.openbind.profiling.pair_norm_bf16 import pair_norm_bf16
    from scripts.openbind.profiling.pair_norm_grad import pair_norm_grad

    case = unpack(torch.load(path, weights_only=True, map_location="cuda:0"))
    for swapped, contiguous_grad in ((False, False), (True, False), (True, True)):
        result = run(
            case,
            pair_norm_grad,
            swapped,
            contiguous_grad,
            direct_control=pair_norm_bf16,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass the verified layer normalization capture")
    main(sys.argv[1])
