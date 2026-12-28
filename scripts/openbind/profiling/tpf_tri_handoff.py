"""Extend a private copy of job 9769 with a transfer and an execution check."""

import inspect

from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.tpf_tri_loaded_check import check_loaded
from scripts.openbind.profiling.tpf_tri_transfer import transfer

WORKER = "8a7405c71b682667c24c40591401cf533476f42ff41e52f9b54757f50f89a7fa"
COUNTS = dict(
    orientations=2,
    forward=4,
    inference=2,
    backward=2,
    input_calls=4,
    output_calls=4,
    output_tensors=4,
    saved_tensors=84,
    gradients=22,
    input_tensors=13,
    rng_checks=2,
)


def extra_cost(cold, row):
    """Validate the extra fields of the worker receipt before timing analysis."""
    require = cold._require
    moves, checks = row["transfers"], row["checks"]
    require(
        type(moves) is list
        and len(moves) == len(row["trials"]) == 4
        and all(
            type(move) is dict
            and move.keys() == {"write_s", "read_s", "bytes"}
            and type(move["bytes"]) is int
            and move["bytes"] == sum(row["file_bytes"].values())
            for move in moves
        )
        and sum(cold._seconds(m["read_s"]) for m in moves) == row["stage_s"]
        and type(checks) is list
        and len(checks) == 8
        and all(
            type(check) is dict
            and check == COUNTS
            and all(type(count) is int for count in check.values())
            for check in checks
        )
    )
    return sum(cold._seconds(m["write_s"]) for m in moves)


def preflight(cold, storage):
    """Check anonymous file support on this mount before spending GPU time."""
    import os
    import stat
    import tempfile

    with tempfile.TemporaryFile(mode="w+b", dir=storage) as test:
        for n in (0, 1):
            info = os.fstat(test.fileno())
            cold._require(
                stat.S_ISREG(info.st_mode)
                and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_uid == os.getuid()
                and info.st_nlink == 0
                and info.st_size == n
            )
            if n == 0:
                test.write(b"x")
                test.flush()
                os.fsync(test.fileno())
        test.seek(0)
        cold._require(test.read() == b"x")


def paired(cold, transfer, wave, cases, storage, pinned, hashes, devices, tags, end):
    """One clean local directory and separate CUDA caches per arm."""
    import os
    import tempfile
    from contextlib import ExitStack
    from pathlib import Path
    from unittest.mock import patch

    moves, trials = [], []
    with ExitStack() as scratch:
        for i, order in enumerate(cases, 1):
            trial = dict(trial=i, order=list(order))
            for key in order:
                temp = tempfile.TemporaryDirectory(dir=cold._root())
                base = Path(scratch.enter_context(temp))
                folder = base / "shared"
                for path in (folder, base / "cuda", base / "cache"):
                    path.mkdir(mode=0o700)
                loading = key == "load"
                if loading:
                    target = folder
                    moves.append(transfer(cold, folder, pinned, hashes, end, storage))
                with patch.dict(
                    os.environ,
                    CUDA_CACHE_PATH=str(base / "cuda"),
                    XDG_CACHE_HOME=str(base / "cache"),
                ):
                    trial[key], _ = wave(
                        folder, devices, hashes if loading else None, tags, end
                    )
                if loading:
                    cold._require(cold._snapshot(folder, hashes) == pinned)
                else:
                    cold._require(not any(folder.iterdir()))
            trials.append(trial)
        execution, checks = wave(target, devices, hashes, tags, end, execute=True)
        cold._require(cold._snapshot(target, hashes) == pinned)
    return moves, trials, execution, checks


def adapt(folder):
    # Only a separate final wave can request "check". It has its own
    # identities, load intervals and deadline but contributes no timed pair.
    marker = "def _times(arm, loading):"
    payload = "\n\n".join(
        [
            f"COUNTS = {COUNTS!r}",
            inspect.getsource(extra_cost),
            inspect.getsource(preflight),
            inspect.getsource(paired),
            inspect.getsource(transfer),
            inspect.getsource(check_loaded),
            marker,
        ]
    )
    path = folder / "tpf_parallel_restore.py"
    text = path.read_text()
    original = text[
        text.index("        start = perf_counter()\n        target.mkdir") : text.index(
            "    require(not any(root.iterdir()) and"
        )
    ]
    replace(
        path,
        WORKER,
        [
            (
                "One verified build, one checked copy, three matched "
                "pairs. All files stay\n"
                "under an empty OF3_TPF_RESTORE in this job's local "
                "TMPDIR. Rank order follows",
                "A nameless file in the job results carries one "
                "private build to scratch.\n"
                "Only local files execute. A separate wave tests "
                "kernels. Rank order follows",
                1,
            ),
            (marker, payload, 1),
            ('("init", "load"))', '("load", "init"), ("init", "load"))', 1),
            (
                '            "trials",',
                '            "trials", "transfers", "checks", "execution",',
                1,
            ),
            ("== (1, 768)", "== (2, 768)", 1),
            (
                "    require(elapsed <= cold.LIMIT)",
                "    elapsed += extra_cost(cold, row) + "
                '_times(row["execution"], True)\n'
                "    require(elapsed <= cold.LIMIT)",
                1,
            ),
            (
                '    require(sys.stdin.readline() == "go\\n")',
                "    mode = sys.stdin.readline()\n"
                '    require(mode == "go\\n" or (mode == "check\\n" '
                "and hashes is not None))",
                1,
            ),
            (
                "    done = perf_counter()",
                "    done = perf_counter()\n"
                "    proof = {}\n"
                '    if mode == "check\\n":\n'
                '        proof["check"] = check_loaded(torch, cold.builder, modules)',
                1,
            ),
            (
                "                start_s=start,",
                "                **proof, start_s=start,",
                1,
            ),
            (
                "hashes, expected, deadline):",
                "hashes, expected, deadline, *, execute=False):",
                1,
            ),
            (
                "                "
                'require(os.write(child.stdin.fileno(), b"go\\n") == 3)',
                '                signal_bytes = b"check\\n" if execute else b"go\\n"\n'
                "                require(os.write(child.stdin.fileno(), "
                "signal_bytes) == len(signal_bytes))",
                1,
            ),
            (
                "                require(child.returncode == 0)",
                "                if child.returncode and "
                're.fullmatch(rb"E[0-4]-[0-9]{1,4}", raw):\n'
                '                    raise SystemExit("Rank failure " + raw.decode())\n'
                "                require(child.returncode == 0)",
                1,
            ),
            (
                "    _times(arm, hashes is not None)",
                "    if execute:\n"
                '        checks = [w.pop("check") for w in rows]\n'
                "        _times(arm, True)\n"
                "        return arm, checks\n"
                "    _times(arm, hashes is not None)",
                1,
            ),
            (
                "    devices = _devices()",
                "    devices = _devices()\n"
                "    storage = cold.builder._private(Path.cwd())\n"
                "    require(storage == Path(__file__).resolve().parents[3] / "
                '("results-" + os.environ["SLURM_JOB_ID"]))\n'
                "    preflight(cold, storage)",
                1,
            ),
            (
                original,
                "        moves, trials, execution, checks = paired(\n"
                "            cold, transfer, _wave, ORDERS, storage, pinned, hashes,\n"
                "            devices, expected, end)\n",
                1,
            ),
            ("            version=1,", "            version=2,", 1),
            (
                "            stage_s=stage_s,",
                '            stage_s=sum(m["read_s"] for m in moves),\n'
                "            transfers=moves,\n"
                "            execution=execution, checks=checks,",
                1,
            ),
        ],
    )
