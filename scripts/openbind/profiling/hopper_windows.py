"""Recover relative rank arrivals from the three original Nsight timelines.

From the private campaign root, run python3 -B - < hopper_windows.py. Keep
only numeric counts and relative milliseconds for the previously exported
shapes. S01's postcheck failed, so its contribution is timing evidence only.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

CASES = {"S01": 384, "S04": 640, "S05": 768}
STEPS = range(221, 245)
SHA = "817905f7dffa4d59a07cca6ac66a7a531dde1757a37af7896ccf63508ac361aa"
FIELDS = ("rank", "arrival", "cycles", "sample", "end", "loss", "backward", "reduce")


def check(condition):
    if not condition:
        raise ValueError("Inconsistent rank windows")


def numeric(value):
    if type(value) is list:
        return all(numeric(x) for x in value)
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def project(entry):
    result = []
    check(len(entry["ranks"]) == 8)
    for i, row in enumerate(entry["ranks"]):
        values = {key: row[key] for key in FIELDS}
        counts = values["sample"]
        check(
            set(counts) == {"token_mask", "atom_mask"}
            and all(type(v) is int and v > 0 for v in counts.values())
            and all(numeric(values[k]) for k in FIELDS if k != "sample")
            and row["rank"] == i
            and len(row["reduce"]) == 3
            and row["arrival"] == row["reduce"][0][0]
        )
        result.append(values)
    arrivals = [r["arrival"] for r in result]
    check(entry["late"] == arrivals.index(max(arrivals)) and numeric(entry["skew"]))
    return dict(late=entry["late"], skew=entry["skew"], ranks=result)


def extract(root):
    attempts = {}
    for key, crop in CASES.items():
        config = f"cueq {crop} nsys 232 238 244 0".split()
        (attempt,) = [
            f.parent for f in root.glob("*/config") if f.read_text().split() == config
        ]
        check(
            all(
                int((attempt / f"rank-{r}/prefix").read_text()) == 244 for r in range(8)
            )
        )
        if key != "S01":
            check((attempt / "partial-verified").is_file())
        attempts[key] = attempt
    # Load only the exact archived timeline reader. S01 predates the corrected
    # audit-path handling and has no copy of the reader in its own directory.
    script = attempts["S05"] / "tools/timeline.py"
    data = script.read_bytes()
    check(hashlib.sha256(data).hexdigest() == SHA)
    namespace = {"__name__": "timeline"}
    exec(compile(data, "timeline.py", "exec"), namespace)
    return {
        key: {
            str(k): project(row)
            for k, row in namespace["extract"](attempt, STEPS.start, STEPS[-1]).items()
        }
        for key, attempt in attempts.items()
    }


if __name__ == "__main__":
    try:
        print(json.dumps(extract(Path.cwd()), allow_nan=False, separators=(",", ":")))
    except (KeyError, IndexError, ValueError, OSError, TypeError):
        sys.exit("Rank window extraction failed")
