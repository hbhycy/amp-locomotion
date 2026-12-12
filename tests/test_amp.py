import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from report import summarize
from speed import SpeedCommand


class ControllerTests(unittest.TestCase):
    def test_fixed_gain(self):
        controller = SpeedCommand(feedback=False)
        self.assertAlmostEqual(controller.apply(.6), .408)
        self.assertEqual(controller.apply(0), 0)

    def test_immediate_stop(self):
        controller = SpeedCommand()
        self.assertAlmostEqual(controller.apply(.6), .42)
        controller.observe(.5)
        self.assertAlmostEqual(controller.filtered, .02)
        self.assertEqual(controller.apply(0), 0)

    def test_near_rest(self):
        controller = SpeedCommand(release="near_rest")
        for _ in range(10):
            controller.observe(.6)
        self.assertLess(controller.apply(0), 0)
        for _ in range(50):
            controller.observe(0)
        self.assertEqual(controller.apply(0), 0)

    def test_limit(self):
        controller = SpeedCommand(release=None)
        for _ in range(100):
            controller.apply(1)
        self.assertEqual(controller.correction, .4)
        for _ in range(100):
            controller.observe(2)
            controller.apply(0)
        self.assertEqual(controller.correction, -.4)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            SpeedCommand(release="unknown").apply(0)


class ArchiveTests(unittest.TestCase):
    def test_paired_trials(self):
        rows = json.loads((ROOT / "evidence/stop-summary.json").read_text())
        self.assertEqual(len(rows), 64)
        with redirect_stdout(StringIO()):
            self.assertEqual(summarize(rows), (19, 22))
            with self.assertRaises(ValueError):
                summarize(rows + rows[:1])
        neutral = {r["mode"]: r for r in rows if r["start"] == "neutral" and r["speed"] == .6}
        self.assertAlmostEqual(neutral["integral"]["reverse_m"], .36778, places=5)
        self.assertAlmostEqual(neutral["immediate"]["reverse_m"], .01415, places=5)


if __name__ == "__main__":
    unittest.main()
