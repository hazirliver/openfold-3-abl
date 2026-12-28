"""Keep the offline comparison tied to verified measurement summaries."""

import unittest

from scripts.openbind.profiling import hopper_timing as timing


class Viewer(unittest.TestCase):
    def test_fresh(self):
        payload = timing.payload()
        markup = timing.PAGE.read_text()
        self.assertEqual(timing.refresh(markup, payload), markup)
        self.assertEqual(set(payload["training"]), {42, 43})
        self.assertEqual(set(payload["additional"]), {"full", "graph", "gate"})
        self.assertEqual(payload["additional"]["full"]["allocation"], 4.78)
        self.assertEqual(payload["additional"]["gate"]["arms"][0][0], 10397)
        for record in payload["training"].values():
            self.assertTrue(all(0 < ms <= 400 for ms in record["blocks"]))
        for job, panel in payload["captures"].items():
            self.assertEqual(len(panel["steps"]), 32 if job in (10412, 10716) else 31)
            self.assertEqual(len(panel["gaps"]), 10)

    def test_untrusted_labels(self):
        old = timing.MARK + "{}</script>"
        raw = timing.refresh(old, {"phase": "</script>"})
        self.assertEqual(raw.count("</script>"), 1)
        with self.assertRaises(ValueError):
            timing.refresh(old + old, {})


if __name__ == "__main__":
    unittest.main()
