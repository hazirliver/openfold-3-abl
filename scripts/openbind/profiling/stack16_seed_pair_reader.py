"""Bind a disposable 16-rank comparison to the independent seed-43 CPU draws.

The two prefix runs supply the compiler and optimizer checks. The CPU audit
and 9130 supply all expected inputs, heights, recycling and LR values. The
two timed arms must still match each other, including endpoint replay.
"""

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling import stack16_optimizer as original
from scripts.openbind.profiling import stack16_seed_audit as audit
from scripts.openbind.profiling import stack16_seed_optimizer as optimizer
from scripts.openbind.profiling import stack16_seed_reader as reader
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

DELIVERY = "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
OPTIMIZER = "ae6f999c2069d5c9ccee4f82d1d10f57161258863bab7312381ffa00b44c6b05"

REFERENCE = """
def _schedule(base, evidence):
    from scripts.openbind.summarize import fingerprint
    import hashlib

    def digest(obj, canonical=True):
        options = dict(sort_keys=True, separators=(",", ":")) if canonical else {}
        raw = json.dumps(obj, allow_nan=False, **options).encode()
        return hashlib.sha256(raw).hexdigest()

    wide, epochs, draws, lr = evidence
    previous, stack16.audit.RANKS = stack16.audit.RANKS, 16
    try:
        narrow, old_epochs = stack16.audit.load_audit(base / "audit-8502", 2)
    finally:
        stack16.audit.RANKS = previous
    heights = [[x["height"] for x in rank[200:]] for rank in wide]
    require(
        digest(old_epochs) == CPU["audit384_sha256"]
        and digest(epochs) == CPU["audit768_sha256"]
        and digest([narrow, wide]) == CPU["ordered_draws_sha256"]
        and digest(heights, False) == CPU["heights_sha256"]
        and digest([row[:5] for row in heights], False) == CPU["prefix_heights_sha256"]
        and list(draws) == list(lr) == list(range(201,401))
        and len(heights) == 16 and all(len(row) == 200 for row in heights),
        "Wrong independent CPU or recycle evidence",
    )
    batches = [
        [dict(wide[r][s-1], recycles=draws[s][r]["recycles"]) for r in RANKS]
        for s in range(201,401)
    ]
    expected = fingerprint(batches)
    require(
        all(expected.values())
        and expected["recycles"] == CPU["recycles_sha256"]
        and sum(m["valid_tokens"] for b in batches for m in b) == CPU["valid_tokens"]
        and sum(m["valid_tokens"] for b in batches[20:] for m in b)
        == CPU["timed_valid_tokens"],
        "Wrong training inputs",
    )
    return heights, expected


def _reference(root):
    base = root.parents[1]
    paths = [base / name for name in (SMOKE, OPTIMIZER)]
    plain, other = [run.parents[2] for run in paths]
    require(
        len({root, plain, other}) == 3
        and all(p.resolve(strict=True) == p for p in paths),
        "Aliased smoke evidence",
    )
    proof = stack16.extract(plain, int(paths[0].name.split("-")[-1]))
    require(
        proof["matched_prefix_heights"] == proof["matched_samples"] == 80
        and proof["backward_checks"] == 12480 and proof["compiled_calls"] == 2560
        and proof["audit_job"] == 9673 and proof["schedule_job"] == 9130,
        "Wrong 16-rank smoke",
    )
    for name in ("metrics.py","dispatch.py","pilot_rank.py","replay.py","turbo.py"):
        sources = [
            campaign / side / "src/scripts/openbind" / name
            for campaign, side in (
                (plain,"candidate"),(other,"candidate"),
                (root,"baseline"),(root,"candidate"),
            )
        ]
        require(
            all(src.resolve(strict=True) == src for src in sources)
            and len({rerun.sha(src) for src in sources}) == 1,
            "Different measurement helper",
        )
    evidence = stack16.schedule(base)
    heights, hashes = _schedule(base, evidence)
    config = stack16.metrics(plain, paths[0], evidence, True)[0]
    calls = read(paths[0] / "dispatch.json")
    return evidence, calls, heights, config, hashes


"""

ARM = """    summary, _, _, timed, lr = data
    require(
        calls == expected
        and actual == heights
        and current == config
        and summary["finite"] is True
        and summary["world_size"] == summary["distinct_devices"] == 16
        and summary["input_hashes"] == hashes
        and timed == stack16.TIMED and lr == evidence[3]
        and all(summary["provenance"].get(k) for k in (
            "source", "data", "runtime", "instrumentation", "dispatch_observed",
            "placement",
        )),
        "Unmatched independent seed-43 configuration, inputs or dispatch",
    )
"""


def _section(text, start, end):
    return text[text.index(start) : text.index(end, text.index(start))]


def adapt(folder, plain, batched, receipt):
    from scripts.openbind.profiling import stack16_seed_pair as build

    build._references(plain, batched)
    audit.validate(receipt, 9673)
    for name, pin in (
        (delivery.ENTRY, build.DELIVERY_RANK),
        (original.ENTRY, build.OPTIMIZER_RANK),
        ("stack16.py", reader.READER),
        ("stack16_optimizer_smoke.py", optimizer.READER),
    ):
        path = folder / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == pin)
    first = folder / "stack16_delivery.py"
    second = folder / "stack16_optimizer.py"
    text = first.read_text()
    # The old delivery comparison has different arms and no place in this pair.
    replace(
        first,
        DELIVERY,
        [
            (
                _section(text, '"""Check the synchronous', "import json"),
                '"""Seed-43 delivery checks for both 16-rank optimizer arms."""\n\n',
                1,
            ),
            (
                _section(text, 'SMOKE = "', "PINS = {"),
                f"SMOKE = {plain!r}\nOPTIMIZER = {batched!r}\nCPU = {receipt!r}\n",
                1,
            ),
            (
                "stack16_control_reference=CONTROL,",
                'stack16_audit_sha256=CPU["receipt_sha256"],',
                1,
            ),
            (delivery.PINS["queue_thread.py"], build.QUEUE, 1),
            (delivery.PINS[delivery.ENTRY], build.DELIVERY_RANK, 1),
            (_section(text, "def _reference(root):", "def preflight("), REFERENCE, 1),
            (text[text.index("def _arm(") :], "", 1),
        ],
    )
    text = second.read_text()
    replace(
        second,
        OPTIMIZER,
        [
            ("the 9368 workload", "audit 9673", 1),
            (original.RANK, build.OPTIMIZER_RANK, 1),
            (reader.SOURCE, reader.READER, 1),
            (DELIVERY, rerun.sha(first), 1),
            (optimizer.SOURCE, optimizer.READER, 1),
            (
                'int(optimizer_smoke_reference.split("-")[-1]) > 9552',
                "optimizer_smoke_reference == delivery.OPTIMIZER",
                1,
            ),
            ("heights, config, archive = ref", "heights, config, hashes = ref", 1),
            (
                _section(
                    text,
                    "    match = compare(data, archive)",
                    "    stats = stack16.clean(",
                ),
                ARM,
                1,
            ),
            ('match["same_rank_placement"]', 'summary["provenance"]["placement"]', 1),
            (
                "        reference_job=9368,\n        smoke_job=9367,",
                "        train_seed=43,\n        audit384_job=8502,\n"
                '        smoke_job=int(delivery.SMOKE.split("-")[-1]),',
                1,
            ),
            ("parent_job=8433,", "parent_job=8529,", 1),
            ("audit_job=8432,", "audit_job=9673,", 1),
            ("schedule_job=9007,", "schedule_job=9130,", 1),
            ("same_reference_placement=identity[1],", "same_pair_placement=True,", 1),
        ],
    )
