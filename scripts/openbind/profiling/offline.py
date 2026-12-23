"""Package sanitized findings and measurements into an offline HTML file."""

import base64
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from gpu_views import NAMES, load_gpu, verify_gpu
from plots import ROOT


def build():
    exports = ROOT / "exports"
    profiles = json.loads((exports / "details/P01.json").read_text())
    figures = {
        p.stem: base64.b64encode(p.read_bytes()).decode()
        for p in sorted((ROOT / "figures").glob("*.svg"))
    }
    with (exports / "counters.csv").open() as f:
        counters = list(csv.DictReader(f))
    guide = json.loads((exports / "guide.json").read_text())
    for item in guide:
        item["src"] = base64.b64encode(
            (ROOT / "visuals" / item["file"]).read_bytes()
        ).decode()
    device = load_gpu()
    verify_gpu(device)
    data = {
        "device": device,
        "deviceNames": NAMES,
        "guide": guide,
        "figures": figures,
        "topics": json.loads((exports / "briefing.json").read_text()),
        "profiles": profiles,
        "counters": counters,
    }
    template = Path(__file__).with_name("offline.html").read_text()
    template = template.replace(
        "<!--DEVICE-->", Path(__file__).with_name("gpu.html").read_text()
    ).replace("/*GPU*/", Path(__file__).with_name("gpu.js").read_text())
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    target = ROOT / "visuals/H100-profiling.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(template.replace("/*DATA*/", payload))
    with ZipFile(target.with_name("H100-offline.zip"), "w") as archive:
        archive.writestr(
            ZipInfo("RUNS.html"),
            (ROOT / "visuals/RUNS.html").read_bytes(),
            ZIP_DEFLATED,
        )
        for folder in ("visuals", "figures"):
            for path in sorted((ROOT / folder).glob("P01-*")):
                archive.writestr(ZipInfo(path.name), path.read_bytes(), ZIP_DEFLATED)
        archive.writestr(ZipInfo(target.name), target.read_bytes(), ZIP_DEFLATED)


if __name__ == "__main__":
    build()
