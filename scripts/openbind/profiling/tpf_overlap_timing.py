"""Check the short shadow runs and the full concurrent training clock."""

from scripts.openbind.profiling import tpf_concurrent_prefix as prefix
from scripts.openbind.profiling import tpf_concurrent_report as report
from scripts.openbind.profiling.hopper_checks import require

SHADOWS = {
    "serial": (
        10037,
        "5d73fa8088be24d77fe23a6f19486e634834cbdde24c723f126a4b8778d5cc80",
    ),
    "concurrent": (
        10038,
        "2e83b53723fc1f3d8677fe5ef9a3dd456540a5ddcf3681525b1341cb8f5642b7",
    ),
}


def timing(startup, job, receipt):
    return prefix.startup_clock(
        startup,
        "concurrent",
        job,
        receipt,
        prefix.prior.pins(),
        prefix.gate,
        training=True,
    )


def prior(root=report.card.ROOT):
    """Verify the two published clock records and the historical 1% budget."""
    checks = []
    for mode, (job, sha) in SHADOWS.items():
        path = root / f"tpf-concurrent-768-{mode}.json"
        require(path.resolve(strict=True) == path and prefix.rerun.sha(path) == sha)
        data = report.card.read(path)
        require(data["job"] == job)
        checks.append(report.checked(data, mode))
        if mode == "concurrent":
            require(timing(data["startup"], job, data["build"]) == data["timing"])
    release, _ = report.charges(*checks)
    limits = {seed: limit for seed, _, _, limit in report.budgets(root)}
    require(set(limits) == {42, 43} and max(0, release) <= min(limits.values()))
    return release
