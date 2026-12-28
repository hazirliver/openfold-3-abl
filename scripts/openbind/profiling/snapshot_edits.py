"""Rewrite only known, private pilot copies and check Python or shell syntax."""

import subprocess

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require


def replace(path, pin, changes):
    require(
        path.resolve(strict=True) == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and not path.is_relative_to(rerun.HERE)
        and rerun.sha(path) == pin
    )
    text = path.read_text()
    for old, new, count in changes:
        require(text.count(old) == count)
        text = text.replace(old, new)
    if path.suffix == ".py":
        compile(text, path.name, "exec")
    else:
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    path.write_text(text)
