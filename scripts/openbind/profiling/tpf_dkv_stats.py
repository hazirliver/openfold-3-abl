"""Compose the 9420 and 9549 changes in the private 768-token SR leaf.

Both input variants must reproduce their pinned CUDA translation units
independently from stock. The stage G substitution applies only to 9420's
extra specialization, preserving its launch, wave and occupancy checks.
Build the result in disposable scratch space only.
"""

import hashlib

STOCK = "94a621875e72833592e2990635725d01ccf334ca766980f4491ef2f759bf6db9"
STATS = "41ce711b727fdbad2120628c928a1c96a62f488626d1c7686fd0d7156ca126b9"
DKV = "68edecbce95232c134e095b942fc07c7d02eca7ee5cb6802587d0b8b4784a350"
VARIANT = "684f03f8239de1f25bed557859d5cb8fccc2c550dcf0d89cdf544ddc40dfe5b9"


def _verify(source, digest):
    if type(source) is not bytes or hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Unexpected SR source digest")


def _stage(source, kernel):
    entry = b"void " + kernel + b"("
    if source.count(entry) != 1:
        raise ValueError("Expected one SR leaf definition")
    start = source.index(entry)
    end = source.index(b"\n}\n", start)
    first = source.index(b"// G. dV", start, end)
    last = source.index(b"// Publish the completed dBias", first, end)
    return source[first:last]


def _generate(source):
    _verify(source, STOCK)
    from scripts.openbind.profiling import tpf_dkv_variant as dkv
    from scripts.openbind.profiling import tpf_tune_stats as stats

    staged = stats.transform(source)
    _verify(staged, STATS)
    products = dkv.transform(source)
    _verify(products, DKV)
    original = _stage(source, stats._LEAF)
    replacement = _stage(products, stats._LEAF)
    helper = dkv._helper()
    if (
        _stage(staged, stats._VARIANT) != original
        or products.count(helper) != 1
        or products.count(dkv._NOTICE) != 1
    ):
        raise ValueError("Incompatible stage G variants")
    # The original SR template precedes the additional one. Restrict both
    # the helper insertion and replacement to the latter's source range.
    kernel = staged.index(b"void " + stats._VARIANT + b"(")
    insert = staged.rindex(b"template <", 0, kernel)
    first = staged.index(original, kernel)
    notice = staged.index(b"\n") + 1
    return (
        staged[:notice]
        + dkv._NOTICE
        + staged[notice:insert]
        + helper
        + staged[insert:first]
        + replacement
        + staged[first + len(original) :]
    )


def transform(source: bytes) -> bytes:
    result = _generate(source)
    _verify(result, VARIANT)
    return result
