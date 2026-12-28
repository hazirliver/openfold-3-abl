"""Restricted 768x4x32 output layout for the pinned SM90a backward."""

import hashlib

from scripts.openbind.profiling import tpf_wave
from scripts.openbind.profiling.hopper_checks import require

PIN = tpf_wave.PIN
DIRECT_PIN = "c84764e1e9c8d95c412fa85774a05c44fca7e2488569bd8fd74d7ee1a951fede"
# Only the BF16 stores change. The continuation and both reduction trees
# stay in their original layout. Wave offsets are multiples of a full plane.
KEY = """          const int projected = ((static_cast<int>(slot_plane(slot)) * 768
              + key_start + warp_key_start + row) * 4 + head) * 32 + column;
"""
QUERY = """    const int pos = static_cast<int>(linear);
    const int plane = pos / (4 * 768 * 32);
    const int head = pos / (768 * 32) % 4;
    const int row = pos / 32 % 768;
    const int projected = ((plane * 768 + row) * 4 + head) * 32 + pos % 32;
    *reinterpret_cast<uint4*>(out_dq + projected) = packed;"""


def stores(source):
    require(hashlib.sha256(source).hexdigest() == PIN)
    old, marker, stats = source.decode().partition(
        "void turbopairformer_sr_leaf_kernel_stats("
    )
    require(marker and stats.count(marker) == 0)
    final = "        if (final_query_stripe) {\n"
    require(stats.count(final) == 1)
    stats = stats.replace(final, final + KEY)
    require(stats.count(KEY) == 1)
    for name in ("dk", "dv"):
        target = f"out_{name} + index)"
        require(stats.count(target) == 1)
        stats = stats.replace(target, f"out_{name} + projected)")
    dq = "    *reinterpret_cast<uint4*>(out_dq + linear) = packed;"
    require(stats.count(dq) == 1)
    return (old + marker + stats.replace(dq, QUERY)).encode()


def as_logical(grads):
    """Expose projection-ordered storage through the operator's original API."""
    q, k, v, bias = grads
    return (*(t.view(1, 768, 768, 4, 32).transpose(-2, -3) for t in (q, k, v)), bias)
