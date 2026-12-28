"""Assemble the verified dual trial and a clean installed control in scratch."""

import hashlib
import shutil

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_joint_pair as pair
from scripts.openbind.profiling import tpf_dual_prefix as prefix
from scripts.openbind.profiling import tpf_tri_pair as tri
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

SMOKE = 9799
UPSTREAM = "repeat-ybw8FkKv"
LAUNCH = "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517"
ADAPTER = "445be20437a6109f011aa7f52d33052fc0c55f6e4f2c8120981cd89696837c13"
ATTN = "tpf_attn_timing.py"
TIMING = "tpf_joint_timing.py"


def _launch(path):
    # The existing queue runs in plan order and requires afterok for job two.
    guard = "candidate-joint-{} && -z ${{AFTER_OK:-}} || $RUN_KEY == candidate-joint-{}"
    original = 'receipt = tpf_joint_build.build(expected=plan["tpf_joint_text"])'
    replace(
        path,
        LAUNCH,
        [
            (
                guard.format("original", "tiles"),
                guard.format("tiles", "original"),
                1,
            ),
            (
                "if [[ -f $tools/tpf_joint_route.py ]]; then",
                """if [[ $RUN_KEY == candidate-joint-original ]]; then
    [[ $compiled_pair == 1 && $mode == off && $STOP == 400 ]]
    [[ -z ${OF3_REPLAY:-} && -z ${OF3_TPF_JOINT:-} && ! -e $attempt/tools/prebuild.sh ]]
elif [[ -f $tools/tpf_joint_route.py ]]; then""",
                1,
            ),
            (
                original,
                f"""from time import perf_counter
start = perf_counter()
{original}
elapsed = perf_counter() - start
with (Path(os.environ["ATTEMPT"])/"joint-seconds.json").open("x") as target:
    json.dump(elapsed, target, allow_nan=False)""",
                1,
            ),
        ],
    )
    raw = path.read_bytes().split(b"<<'JOINT'\n")
    require(len(raw) == 2)
    first, other = raw[1].split(b"\nJOINT\n")
    require(first and other)
    return hashlib.sha256(first + b"\n").hexdigest()


_BIND = """    mode = MODES[pair.KEYS.index(key)]
    public = folder / "joint-build.json"
    if mode == "original":
        _require("OF3_TPF_JOINT" not in env
                 and not os.path.lexists(public)
                 and not os.path.lexists(folder / "tools/prebuild.sh"))
    else:
        from scripts.openbind.profiling import hopper_checks, tpf_dual_build
        _require(env.get("OF3_TPF_JOINT") and public.is_file()
                 and not public.is_symlink())
        receipt = build.validate(
            json.loads(public.read_bytes(), object_pairs_hook=hopper_checks.unique),
            plan["tpf_joint_text"],
        )
        _require(receipt == tpf_dual_build._verify(
            tpf_dual_build._root(), plan["tpf_joint_text"]
        ))
    return folder, rank, mode"""


def _rank(path):
    text = path.read_text()
    start = "    # Bind the attempt"
    replace(
        path,
        pair.RANK,
        [
            (
                text[text.index("FIELDS = ") : text.index("def _require(")],
                "FIELDS = timing.FIELDS\n\n\n",
                1,
            ),
            ('and env.get("OF3_TPF_JOINT")', 'and not env.get("OF3_TPF_TRI")', 1),
            (text[text.index(start) : text.index("\n\n\ndef run(")], _BIND, 1),
            (
                "    rows = []",
                """    if mode == "original":
        # Same delivery and replay code, no custom metric or operator hooks.
        receive_rank.run(path, rank, "candidate-receive", directory,
                         metrics, pilot_rank, queue_thread)
        _require(not os.path.lexists(directory / "joint-counts.json"))
        return
    _require(mode == "tiles")
    rows = []""",
                1,
            ),
        ],
    )


_COVERAGE = """    elapsed = folder / "joint-seconds.json"
    script = folder / "tools/prebuild.sh"
    require(
        mode in ("original", "tiles") and not folder.is_symlink()
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not any(folder.glob("prefix.json")),
        "Unexpected timing mode or shadow checks",
    )
    if mode == "original":
        require(
            not any(folder.glob("joint-*"))
            and not any(folder.glob("rank-*/joint-*"))
            and not script.exists() and not script.is_symlink(),
            "Unexpected custom build or coverage in installed control",
        )
        return dict(custom_build=0, custom_hooks=0)
    require(
        script.is_file() and not script.is_symlink()
        and rerun.sha(script) == "<PREBUILD>"
        and elapsed.is_file() and not elapsed.is_symlink()
        and type(read(elapsed)) is float and 0 < read(elapsed) < 720,
        "Unverified private build timing",
    )
"""


def _reader(path, folder, prebuild):
    """Report original, tiles in logical order. Require the opposite ledger."""
    verify = 'plan.get("tpf_joint_sha256") == rerun.TPF_JOINT_BUNDLE'
    stock = '    build = folder / "joint-build.json"\n'
    count = "    for rank in range(8):\n        rows = read(folder / "
    count += 'f"rank-{rank}/joint-counts.json")'
    attention_sha = rerun.sha(folder / ATTN)
    guard = '        and rerun.sha(tools / "tpf_joint_timing.py") == TIMING'
    replace(
        path,
        tri.READER,
        [
            (pair.RANK, rerun.sha(folder / pair.ENTRY), 1),
            (pair.TIMING, rerun.sha(folder / TIMING), 1),
            (
                'ENTRY, "tpf_joint_timing.py"),',
                f'ENTRY, "tpf_joint_timing.py", "{ATTN}"),',
                1,
            ),
            (
                guard,
                guard
                + f'\n        and rerun.sha(tools / "{ATTN}") == "{attention_sha}"',
                1,
            ),
            (pair.SMOKE, "profiling/" + UPSTREAM, 1),
            ("9571", str(SMOKE), 8),
            (
                verify,
                verify
                + '\n        and plan["manifests"]["candidate/helpers"] == '
                + f'"{prefix.HELPERS}"',
                1,
            ),
            ('row["checked_forward"]', 'row["attention"]["checked_forward"]', 1),
            ('row["checked_backward"]', 'row["attention"]["checked_backward"]', 1),
            (
                'row["rng_checks"] for row in rows) == 19136',
                """row["attention"]["rng_checks"] for row in rows) == 19136
        and sum(row["multiplication"]["checked_forward"] for row in rows) == 14976
        and sum(row["multiplication"]["backward"] for row in rows) == 4160""",
                1,
            ),
            ("for key in KEYS],", "for key in reversed(KEYS)],", 1),
            ("< original_job < tiles_job", "< tiles_job < original_job", 1),
            (
                "zip(KEYS, jobs, strict=True)]",
                "zip(KEYS[::-1], jobs[::-1], strict=True)]",
                1,
            ),
            (
                "Expected original then tiles timing jobs",
                "Expected tiles then original timing jobs",
                1,
            ),
            (stock, stock + _COVERAGE.replace("<PREBUILD>", prebuild), 1),
            (
                "tools/prebuild.sh\"') == 1",
                "tools/prebuild.sh\"') == int(key == KEYS[1])",
                1,
            ),
            (
                count,
                """    if key == KEYS[0]:
        # Only the shared receiver and replay checks supply control coverage.
        result["coverage"].update(ranks=8, updates=200, rank_updates=1600)
        replay = stack_index_pair._replay(compare_runs.run_path(folder))
        return result, data, host, replay
"""
                + count,
                1,
            ),
        ],
    )


def stage(root):
    folder = prefix.stage(root)
    for src_name, dst_name in [
        *((n, n) for n in tri.EXTRA[:-1]),
        (TIMING, ATTN),
        ("tpf_dual_timing.py", TIMING),
    ]:
        src, dst = rerun.HERE / src_name, folder / dst_name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    replace(
        folder / ATTN,
        pair.TIMING,
        [("import tpf_joint_route as route", "import tpf_attn_route as route", 2)],
    )
    replace(
        folder / TIMING,
        ADAPTER,
        [
            (
                "import tpf_joint_timing as attention",
                "import tpf_attn_timing as attention",
                2,
            )
        ],
    )
    prebuild = _launch(folder / "launch.sh")
    _rank(folder / pair.ENTRY)
    _reader(folder / "stack_joint_pair.py", folder, prebuild)
    return folder, prebuild
