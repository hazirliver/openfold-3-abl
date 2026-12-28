"""Check final indices and batched table decisions on five rank-local draws.

This smoke-only hook runs the stock function on the same arguments before
the candidate. It synchronizes for equality checks and is unsuitable for timing.
The login-side receipt validator needs only the standard library.
"""

import hashlib
import importlib.util
import inspect
import os
import random
from functools import wraps
from pathlib import Path
from unittest.mock import patch

_SOURCE = "openfold3/core/utils/permutation_alignment.py"
_SHA = "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935"
_COUNTS = (
    "calls",
    "indices",
    "helpers",
    "reference_splits",
    "fallbacks",
    "groups",
    "fallback_groups",
    "batch_calls",
    "batch_fallbacks",
    "batch_tables",
    "batch_groups",
)


class VerificationFailed(BaseException):
    """Escape safe_multi_chain_permutation_alignment's broad except Exception."""


def validate(rows, rank):
    """Group counts include both sides. Table coverage counts prediction keys once."""
    if type(rank) is not int or rank < 0 or type(rows) is not list or len(rows) != 5:
        raise ValueError("Expected a five-update group-index prefix")
    for step, row in enumerate(rows, 201):
        if (
            type(row) is not dict
            or row.keys() != {"rank", "step", "exact", "rng_equal", *_COUNTS}
            or not all(type(v) is int for v in row.values())
            or row["rank"] != rank
            or row["step"] != step
            or row["exact"] != 1
            or row["rng_equal"] != 1
            or row["calls"] != 1
            or row["indices"] <= 0
            or row["helpers"] <= 0
            or row["helpers"] % 2
            or row["helpers"] != row["reference_splits"]
            or not 0 <= row["fallbacks"] <= row["helpers"]
            or row["groups"] <= 0
            or row["batch_calls"] + row["batch_fallbacks"] != row["helpers"] // 2
            or row["batch_fallbacks"] < 0
            or not 0
            <= row["batch_calls"]
            <= row["batch_groups"]
            <= row["batch_tables"]
            <= row["groups"]
            or (not row["batch_calls"] and row["batch_groups"])
            or (
                not row["batch_fallbacks"]
                and row["batch_groups"] != row["batch_tables"]
            )
            or not 0 <= row["fallback_groups"] <= row["groups"]
            or (row["fallbacks"] == 0 and row["fallback_groups"] != 0)
            or row["groups"] - row["fallback_groups"]
            < row["helpers"] - row["fallbacks"]
            or (
                row["fallbacks"] == row["helpers"]
                and row["fallback_groups"] != row["groups"]
            )
        ):
            raise ValueError(f"Invalid group-index receipt on rank {rank} step {step}")
    return {key: sum(row[key] for row in rows) for key in _COUNTS}


def _reference():
    path = Path(os.environ["PAIR_ROOT"]) / "baseline/src" / _SOURCE
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SHA:
        raise ValueError("Group-index reference hash mismatch")
    spec = importlib.util.spec_from_file_location("_stock_group_index", path)
    module = importlib.util.module_from_spec(spec)
    # Execute the verified bytes directly, ignoring any stale bytecode cache.
    exec(spec.loader.source_to_code(source, str(path)), vars(module))
    return module


def install(pl_module, trainer):
    """Wrap only final index construction. Keep the first-batch dispatch hooks."""
    import numpy as np
    import torch

    from openfold3.core.utils import permutation_alignment as candidate

    reference = _reference()
    stock = reference.get_final_atom_permutation_index
    original = candidate.get_final_atom_permutation_index
    signature = inspect.signature(stock)
    if (
        not __debug__
        or not hasattr(candidate, "_split_ordered_groups")
        or not callable(getattr(candidate, "_checked_index_batch", None))
        or signature != inspect.signature(original)
        or getattr(original, "_verified_group_index", False)
    ):
        raise ValueError("Expected one unverified group-index candidate")
    rank = int(trainer.global_rank)
    receipts = []

    def rng(device):
        kind, keys, offset, cached, value = np.random.get_state()
        return (
            random.getstate(),
            (kind, keys.tobytes(), offset, cached, value),
            torch.get_rng_state().numpy().tobytes(),
            torch.cuda.get_rng_state(device).numpy().tobytes()
            if device.type == "cuda"
            else None,
        )

    def equal(actual, expected):
        if (
            not isinstance(actual, torch.Tensor)
            or actual.dtype != expected.dtype
            or actual.device != expected.device
            or not torch.equal(actual, expected)
        ):
            raise ValueError("Group-index tensor mismatch")

    @wraps(original)
    def checked(*args, **kwargs):
        step = int(trainer.global_step) + 1
        try:
            if step != 201 + len(receipts) or step > 205:
                raise ValueError("Missing or duplicate index call")
            bound = signature.bind(*args, **kwargs).arguments
            predicted = bound["pred_positions_aligned"]
            state = rng(predicted.device)
            ref_keys = []
            split = reference.split_feats_by_id

            def record(*a, **kw):
                result = split(*a, **kw)
                ref_keys.append(result[1])
                return result

            with patch.object(reference, "split_feats_by_id", record):
                expected = stock(*args, **kwargs)
            if (
                expected.dtype != torch.long
                or expected.device != predicted.device
                or expected.shape != (predicted.shape[0],)
                or len(ref_keys) != 2 * len(bound["optimal_mol_permutation"])
                or rng(predicted.device) != state
            ):
                raise ValueError("Unexpected stock index or RNG state")

            # Resolve the live helper inside the callback. DispatchCounts wraps
            # it for only the first batch and must still observe each invocation.
            helper = candidate._split_ordered_groups
            fallback = candidate.split_feats_by_id
            check_batch = candidate._checked_index_batch
            helpers = fallbacks = groups = fallback_groups = 0
            batch_calls = batch_fallbacks = batch_tables = batch_groups = 0
            in_helper = False

            def counted_fallback(*a, **kw):
                nonlocal fallbacks
                if not in_helper:
                    raise ValueError("Unexpected stock split outside helper")
                fallbacks += 1
                return fallback(*a, **kw)

            def counted_helper(*a, **kw):
                nonlocal helpers, groups, fallback_groups, in_helper
                before = fallbacks
                in_helper = True
                result = helper(*a, **kw)
                in_helper = False
                equal(result[1], ref_keys[helpers])
                helpers += 1
                groups += result[1].numel()
                if fallbacks > before + 1:
                    raise ValueError("Duplicate stock split")
                if fallbacks > before:
                    fallback_groups += result[1].numel()
                return result

            def counted_batch(keys, choices, targets):
                nonlocal batch_calls, batch_fallbacks, batch_tables, batch_groups
                # Each molecule has two splits and one decision on prediction keys.
                if (
                    helpers != 2 * (batch_calls + batch_fallbacks + 1)
                    or len(keys) != ref_keys[helpers - 2].numel()
                ):
                    raise ValueError("Unexpected index batch coverage")
                accepted = check_batch(keys, choices, targets)
                if type(accepted) is not bool:
                    raise ValueError("Invalid index batch decision")
                batch_tables += len(keys)
                if accepted:
                    batch_calls += 1
                    batch_groups += len(keys)
                else:
                    batch_fallbacks += 1
                return accepted

            with (
                patch.object(candidate, "_split_ordered_groups", counted_helper),
                patch.object(candidate, "split_feats_by_id", counted_fallback),
                patch.object(candidate, "_checked_index_batch", counted_batch),
            ):
                actual = original(*args, **kwargs)
            equal(actual, expected)
            if (
                helpers != len(ref_keys)
                or not helpers
                or batch_calls + batch_fallbacks != helpers // 2
                or not batch_calls <= batch_groups <= batch_tables <= groups
                or rng(predicted.device) != state
            ):
                raise ValueError("Group splitting or RNG mismatch")
            receipts.append(
                dict(
                    rank=rank,
                    step=step,
                    exact=1,
                    rng_equal=1,
                    calls=1,
                    indices=actual.numel(),
                    helpers=helpers,
                    reference_splits=len(ref_keys),
                    fallbacks=fallbacks,
                    groups=groups,
                    fallback_groups=fallback_groups,
                    batch_calls=batch_calls,
                    batch_fallbacks=batch_fallbacks,
                    batch_tables=batch_tables,
                    batch_groups=batch_groups,
                )
            )
            if step == 205:
                validate(receipts, rank)
            return actual
        except Exception as exc:
            raise VerificationFailed(
                f"Group-index verification failed on rank {rank} step {step}"
            ) from exc

    checked._verified_group_index = True
    candidate.get_final_atom_permutation_index = checked
    return receipts
