"""Time the existing five-update replay in a private 8-rank pilot.

Set OF3_CLOCK to a dedicated, newly created absolute directory outside the
training run. Invoke with runner.yaml under srun, then --export once all
ranks have returned successfully. Export needs only the standard library.
Each rank's phases partition its own elapsed time. Detail durations are
nested and write and commit are observed only on rank zero.
"""

import argparse
import json
import os
from pathlib import Path

from scripts.openbind.profiling import rank_clock

WORLD, STOP = 8, 10


def directory():
    folder = Path(os.environ["OF3_CLOCK"])
    if not (folder.is_absolute() and folder.is_dir() and folder.resolve() == folder):
        raise ValueError("Expected a dedicated absolute clock directory")
    return folder


def run(path):
    rank = int(os.environ["SLURM_PROCID"])
    folder = directory()
    run_dir = path.resolve(strict=True).parent
    if (
        rank not in range(WORLD)
        or not path.is_file()
        or folder.is_relative_to(run_dir)
        or run_dir.is_relative_to(folder)
    ):
        raise ValueError("Invalid replay rank or overlapping output directories")
    destination = folder / f"rank-{rank}"
    destination.mkdir(mode=0o700)
    with rank_clock.observe(rank, stop=STOP) as clock:
        from scripts.openbind import pilot_rank

        clock.breakdown = os.environ.get("OF3_CLOCK_DETAIL") == "1"
        clock.attach(pilot_rank)
        pilot_rank.main(path)
        if clock.breakdown:
            init = clock.init_probe.result()

    receipt = rank_clock.validate(clock.receipt, rank, stop=STOP)
    if receipt["world"] != WORLD:
        raise ValueError("Unexpected replay world size")
    if clock.breakdown:
        from scripts.openbind.profiling import rank_clock_init, rank_clock_save

        with (destination / "initializer.json").open("x") as stream:
            json.dump(rank_clock_init.validate(init, rank, receipt), stream)
        if rank == 0:
            with (destination / "serialization.json").open("x") as stream:
                json.dump(
                    rank_clock_save.validate(clock.save_probe.receipt, receipt), stream
                )
    with (destination / "rank-clock.json").open("x") as stream:
        json.dump(receipt, stream, allow_nan=False)


def bounds(values):
    values = list(values)
    return dict(min=min(values), max=max(values))


def details(folder, ranks, size):
    from scripts.openbind.profiling import rank_clock_init, rank_clock_save

    def rows(name, count):
        files = [folder / f"rank-{rank}" / name for rank in range(count)]
        if set(files) != set(folder.glob("rank-*/" + name)):
            raise ValueError("Unexpected clock detail files")
        for file in files:
            if (
                file.resolve(strict=True) != file
                or not file.is_file()
                or file.stat().st_size > 2048
            ):
                raise ValueError("Invalid clock detail file")
        return [json.loads(file.read_bytes()) for file in files]

    init = rank_clock_init.verify(rows("initializer.json", WORLD), ranks)
    save = rank_clock_save.validate(rows("serialization.json", 1)[0], ranks[0])
    if save["bytes"] != size:
        raise ValueError("Inconsistent checkpoint size")
    return dict(initialization=init, serialization=save)


def export(folder):
    """Aggregate after all ranks have finished without reimporting the pilot."""
    ranks = rank_clock.read(folder, WORLD, stop=STOP)

    def grouped(key):
        return {
            label: bounds(r[key][label] for r in ranks if label in r[key])
            for label in ranks[0][key]
        }

    return dict(
        version=1,
        start=ranks[0]["start"],
        stop=STOP,
        world=WORLD,
        ranks=ranks,
        elapsed_ns=bounds(r["elapsed_ns"] for r in ranks),
        outside_epoch_ns=bounds(
            r["elapsed_ns"] - r["phases_ns"]["epoch"] for r in ranks
        ),
        phases_ns=grouped("phases_ns"),
        details_ns=grouped("details_ns"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("config", type=Path, nargs="?")
    mode.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        try:
            result = export(directory())
        except (KeyError, OSError, RuntimeError, ValueError):
            raise SystemExit("Invalid replay clocks") from None
        print(json.dumps(result, allow_nan=False))
    else:
        run(args.config)


if __name__ == "__main__":
    main()
