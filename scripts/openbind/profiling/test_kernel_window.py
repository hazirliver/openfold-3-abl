"""Exercise outer CUDA capture boundaries without a GPU."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call

from scripts.openbind.profiling import kernel_window as kw


class WindowTests(unittest.TestCase):
    def test_brackets_and_markers(self):
        torch, clock = MagicMock(), MagicMock()
        torch.is_grad_enabled.return_value = True
        window = kw.Window(clock, torch, 232, 238)
        for step in range(221, 245):
            with window.span(step, "ema"):
                pass
            with window.span(step, "backward"):
                pass
            window.advance(step)
            self.assertEqual(window.running, 231 <= step < 238)
        self.assertIs(window.finish(), clock.finish.return_value)
        self.assertEqual(clock.span.call_count, 48)
        backend = torch.cuda.cudart.return_value
        backend.cudaProfilerStart.assert_called_once_with()
        backend.cudaProfilerStop.assert_called_once_with()
        self.assertEqual(torch.cuda.check_error.call_count, 2)
        self.assertEqual(
            torch.cuda.nvtx.range.call_args_list,
            [
                call(f"u{step}/r0/c-1/{label}")
                for step in range(232, 239)
                for label in ("grad/ema", "backward/backward")
            ],
        )

    def test_missing_boundary(self):
        clock = kw.Window(MagicMock(), MagicMock(), 232, 238)
        with self.assertRaises(ValueError):
            clock.advance(232)
        for step in range(221, 245):
            if step != 236:
                with clock.span(step, "ema"):
                    pass
            clock.advance(step)
        with self.assertRaises(ValueError):
            clock.finish()

    def test_pair_of_rank_zero_reports_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            for r in range(2):
                (attempt / f"rank-{r}").mkdir()
            for suffix in ("nsys-rep", "sqlite"):
                with self.assertRaises(ValueError):
                    kw.reports(attempt)
                (attempt / "rank-0" / f"window.{suffix}").write_bytes(b"fixture")
            kw.reports(attempt)
            (attempt / "rank-1/window.sqlite").touch()
            with self.assertRaises(ValueError):
                kw.reports(attempt)
