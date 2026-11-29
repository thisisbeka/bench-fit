import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from calibrate import Reading, calibrate, draw, read_pairs


def data(xs, k=2, b=3):
    return [Reading(x, k*x+b) for x in xs]


class CalibrationTests(unittest.TestCase):
    def test_exact_line(self):
        r = calibrate(data(range(8)))
        self.assertEqual(r.ols.slope, 2)
        self.assertEqual(r.ols.offset, 3)
        self.assertEqual(r.r_squared, 1)
        self.assertEqual(r.rmse, 0)
        self.assertFalse(any(p.flagged for p in r.rows))
        ElementTree.fromstring(draw(r))

    def test_decreasing_and_repeated(self):
        r = calibrate(data([1, 1, 2, 3, 3], -3, 7))
        self.assertEqual(r.theil_sen.slope, -3)
        self.assertEqual(r.estimate(1.5)["value"], 2.5)
        self.assertTrue(r.estimate(5)["extrapolated"])

    def test_outlier_not_silently_removed(self):
        points = data(range(10))
        points[3] = Reading(3, 90)
        r = calibrate(points)
        self.assertEqual([p.sample for p in r.rows if p.flagged], [4])
        self.assertNotEqual(r.ols.slope, 2)
        self.assertEqual(r.theil_sen.slope, 2)
        self.assertEqual(len(r.rows), 10)

    def test_noise_floor(self):
        points = data(range(10))
        points[3] = Reading(3, 9.01)
        self.assertFalse(any(r.flagged for r in calibrate(points, noise_floor=.01).rows))

    def test_ols_conditions(self):
        result = calibrate(read_pairs(Path("examples/pressure.csv")))
        self.assertAlmostEqual(sum(r.residual for r in result.rows), 0)
        self.assertAlmostEqual(sum(r.raw*r.residual for r in result.rows), 0)
        self.assertAlmostEqual(sum(r.leverage for r in result.rows), 2)

    def test_invalid(self):
        for bad in [data([1, 2, 3]), data(range(5), 0), data([1, 1, 2, 2]),
                    data([1, 2, 3, math.nan]), data(range(5)) + [Reading(5, math.inf)]]:
            with self.assertRaises(ValueError):
                calibrate(bad)
        with self.assertRaises(ValueError):
            calibrate(data(range(5)), noise_floor=-1)

    def test_example(self):
        r = calibrate(read_pairs(Path("examples/pressure.csv")))
        self.assertAlmostEqual(r.r_squared, .998568, places=6)
        self.assertEqual([p.sample for p in r.rows if p.flagged], [7])
        self.assertAlmostEqual(r.estimate(1520)["value"], 35.3321, places=4)
        ElementTree.fromstring(draw(r))

    def test_cli_predictions(self):
        import json
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "result.json")
            subprocess.run(
                [sys.executable, "calibrate.py", "examples/pressure.csv", "--predict",
                 "1520", "3800", "--json", str(path)], check=True, capture_output=True,
            )
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([r["extrapolated"] for r in report["estimates"]], [False, True])
            self.assertEqual(len(report["rows"]), 11)
