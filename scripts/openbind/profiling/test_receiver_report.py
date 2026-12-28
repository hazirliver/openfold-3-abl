"""Reconcile the archived receiver pair and a fully ready synthetic second pair."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import receiver_activity
from scripts.openbind.profiling import receiver_report as chart


def archived():
    return tuple(
        json.loads((chart.ROOT / name).read_bytes())
        for name in ("receiver-activity-384.json", "zip-receive-12.json")
    )


def ready_pair():
    # Rank zero is slower. Trainer time and mean rank time differ deliberately.
    cycles = {t: t % 4 for t in chart.STEPS}
    draws = {
        (t, r): dict(wait_ns=100_000, ready_minus_request_ns=-5)
        for t in cycles
        for r in range(8)
    }

    def arm(seconds):
        return {
            (t, r): dict(
                seconds=seconds + (r == 0), gpu=80, joules=400 * (seconds + (r == 0))
            )
            for t, r in draws
        }

    activity = dict(
        crop=768,
        jobs=[9357, 9358],
        trainer_saved_ms=1000,
        **receiver_activity.summarize(arm(10), arm(9), cycles, draws),
    )
    pair = dict(
        crop=768,
        depth=8,
        updates=200,
        timed_updates=180,
        world_size=8,
        comparison=dict(
            speedup=1.1,
            throughput_pct=10,
            matched_samples=1600,
            lr_updates=200,
            seconds_saved_per_update=1,
        ),
    )
    for k, job, trainer in (("sync", 9357, 11), ("receive", 9358, 10)):
        joules = 400 * 1440 * (trainer - 7 / 8)
        pair[k] = dict(
            job=job,
            seconds_per_update=trainer,
            timed_seconds=trainer * 180,
            timed_valid_tokens=180000,
            valid_tokens_per_second=1000 / trainer,
            telemetry=dict(
                gpu=80, gpu_spread=0, watts=398, joules=joules, j_update=joules / 180
            ),
            power=dict(limit_w=700, updates=1440, max_update_w=400, mean_counter_w=400),
        )
    pair["receive"]["receiver"] = dict(
        timed=dict(deliveries=1440, ready=1440, wait_ms=0.1, max_wait_ms=0.1)
    )
    return activity, pair


class ReportTest(unittest.TestCase):
    def test_mobile_titles_stay_outside_the_scroll_region(self):
        page = chart.report()
        titles = re.findall(r"<caption>([^<]+)</caption>", page)
        self.assertEqual(len(titles), 3)
        for title in titles:
            mobile = (
                '<div class="mobile-heading">\n'
                f'<div aria-hidden="true">{title}</div>\n'
                '<span aria-hidden="true">↔</span> Scroll sideways to see all columns\n'
                '</div>\n<div class="scroll" tabindex="0" role="region" '
                f'aria-label="{title}">\n<table><caption>{title}</caption>'
            )
            self.assertIn(mobile, page)
        self.assertIn(".mobile-heading{display:none}", page)
        self.assertIn("@media(max-width:600px){\n.mobile-heading{display:block", page)
        self.assertNotIn("caption{display:none", page)

    def test_384_accounting_and_output(self):
        page = chart.report()
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-m",
                "scripts.openbind.profiling.receiver_report",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout, page + "\n")
        for token in (
            "Synchronous · 9360",
            "Background · 9361",
            "+2.64%",
            "+107.37 ms",
            "+107.33",
            "+173.91",
            "-66.59",
            "+3.74 pp",
            "384.35",
            "379.53",
            "391.11",
            "392.50",
            "5,835.8",
            "44.4%",
            "98.0%",
            "4.476 → 9.836",
        ):
            self.assertIn(token, page)
        for tag in ("<caption>", 'tabindex="0"', 'role="region"'):
            self.assertEqual(page.count(tag), 3)
        for token in ("http", "src=", "<script", str(chart.ROOT), "768 tokens"):
            self.assertNotIn(token, page)

    def test_second_pair_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for crop, data in ((384, archived()), (768, ready_pair())):
                (folder / f"receiver-activity-{crop}.json").write_text(
                    json.dumps(data[0])
                )
                (folder / chart.PAIRS[crop][0]).write_text(json.dumps(data[1]))
            self.assertEqual(chart.report(folder), chart.report())
            page = chart.report(folder, include_768=True)
            self.assertEqual(page.count("<section "), 2)
            self.assertIn("+10.00%", page)
            self.assertIn("All 1,440 deliveries were ready", page)
            self.assertIn("10.1250", page)
            self.assertIn("11.0000", page)
            file = folder / "receiver-activity-768.json"
            file.write_text('{"crop":768,' + file.read_text()[1:])
            with self.assertRaises(ValueError):
                chart.report(folder, include_768=True)

    def test_followups_require_identical_schedules_and_named_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def write(name, data):
                (folder / name).write_text(json.dumps(data))

            for crop, source, suffix in (
                (384, archived, "reverse"),
                (768, ready_pair, "loop"),
            ):
                a, b = source()
                if crop == 768:
                    b["reference_job"] = 9310
                    for k in chart.ARMS:
                        b[k]["preclip"] = dict(
                            count=1600, threshold=10, above_threshold=3
                        )
                        b[k]["power"].update(
                            samples=100, full_gpu=90, full_near_limit=10
                        )
                write(f"receiver-activity-{crop}.json", a)
                write(chart.PAIRS[crop][0], b)
                filename, _, jobs = chart.FOLLOWUPS[crop]
                a["jobs"] = jobs
                for k, j in zip(chart.ARMS, jobs, strict=True):
                    b[k]["job"] = j
                if crop == 768:
                    b["receiver_loop"] = True
                write(f"receiver-activity-{crop}-{suffix}.json", a)
                write(filename, b)

            def full():
                return chart.report(folder, include_reverse=True, include_loop=True)

            page = full()
            self.assertEqual(page.count("<section "), 4)
            self.assertEqual(len(set(re.findall('id="(crop[^"]+)"', page))), 4)
            for text in (
                "Background first",
                "Batched optimizer",
                "10.0% → 10.0%",
                "9412",
                "9389",
            ):
                self.assertIn(text, page)
            for crop, field, bad in (
                (768, "receiver_loop", False),
                (768, "reference_job", 9357),
                (384, "cpu_job", 1),
                (384, "candidate_traffic_per_run", {}),
            ):
                name = chart.FOLLOWUPS[crop][0]
                src = json.loads((folder / name).read_bytes())
                write(name, src | {field: bad})
                with self.subTest(field), self.assertRaises(ValueError):
                    full()
                write(name, src)
            src["receive"]["power"]["full_and_90pct"] = 999999
            write(name, src)
            with self.assertRaises(ValueError):
                full()

    def test_cross_checks(self):
        for mutate in (
            lambda a, p: a.update(trainer_saved_ms=a["all"]["saved_ms"]),
            lambda a, p: a["jobs"].reverse(),
            lambda a, p: a["ready"].update(updates=178),
            lambda a, p: a["all"].update(inactive_saved_ms=float("nan")),
            lambda a, p: a["late_events"][1].update(step=260),
            lambda a, p: a["late_events"][1].update(rank=False),
            lambda a, p: a["late_events"][2]["peers"].update(activity_pct=100),
            lambda a, p: a["late_events"][1]["neighbors"].clear(),
            lambda a, p: a["by_recycles"][0].update(updates=48),
            lambda a, p: p["sync"]["telemetry"].update(joules=1234),
            lambda a, p: p["receive"]["telemetry"].update(gpu=99),
            lambda a, p: p["receive"]["receiver"]["timed"].update(ready=1440),
            lambda a, p: p["comparison"].update(throughput_pct=1),
            lambda a, p: p["sync"].update(valid_tokens_per_second=5),
        ):
            a, p = archived()
            mutate(a, p)
            with self.subTest(case=mutate), self.assertRaises(ValueError):
                chart.validate(a, p)
        a, p = ready_pair()
        p["sync"]["power"]["mean_counter_w"] = 475
        with self.assertRaises(ValueError):
            chart.validate(a, p)

    def test_archived_768_when_present(self):
        if not (chart.ROOT / "receiver-activity-768.json").exists():
            self.skipTest("Optional archived 768 activity unavailable")
        self.assertIn("Background · 9358", chart.report(include_768=True))
