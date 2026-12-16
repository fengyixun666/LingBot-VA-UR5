"""Check the provenance join, plotted values and checked-in figure."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from tools.padding_figure import CURVE, TARGET, cohort, read_curve, render


class PaddingFigureTests(unittest.TestCase):
    def test_paired_curve_matches_first_target_summary(self):
        rows = read_curve()
        self.assertEqual(cohort(rows[0]), (5, 5))
        self.assertEqual(len(rows), 12)
        self.assertEqual(tuple(round(x, 2) for x in rows[0]), (22.58, 9.26))
        self.assertEqual(tuple(round(x, 2) for x in rows[-1]), (37.60, 26.04))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            cohort(rows[0][::-1])

    def test_incomplete_or_invalid_curve_is_rejected(self):
        header, *rows = CURVE.read_text(encoding="ascii").splitlines()
        for variant in (
            [header, *rows[:-1]],
            [header, rows[0], rows[0], *rows[2:]],
            [header, "1,12,nan", *rows[1:]],
            [header, "1,41,0", *rows[1:]],
            [header, "1,0,-1", *rows[1:]],
            [header, "1,0,1,2", *rows[1:]],
            ["target,mean_b_mm,mean_a_mm", *rows],
        ):
            with (
                self.subTest(variant=variant),
                patch.object(Path, "open", return_value=io.StringIO("\n".join(variant))),
            ):
                with self.assertRaises(ValueError):
                    read_curve()

    def test_svg_is_current_and_labeled(self):
        text = render()
        self.assertEqual(TARGET.read_bytes(), text.encode("utf-8"))
        root = ET.fromstring(text)
        self.assertEqual(root.get("role"), "img")
        self.assertIn("5 scenes × 5 seeds", text)
        self.assertIn("25 matched pairs", text)
        self.assertIn("22.58", text)
        self.assertIn("9.26 mm", text)
        for node in root.findall(".//{*}text"):
            self.assertGreaterEqual(int(node.get("font-size")), 17)
        for group, count in (("conditions", 4), ("targets", 12)):
            slots = root.findall(f".//*[@id='{group}']/{{*}}rect")
            self.assertEqual(len(slots), count)

    def test_both_polylines_use_the_same_zero_based_scale(self):
        root = ET.fromstring(render())
        for column, key in enumerate(("A", "B")):
            curve = root.find(f".//*[@id='curve-{key}']/{{*}}polyline")
            coordinates = curve.get("points").split()
            self.assertEqual(len(coordinates), 12)
            for i, (point, data) in enumerate(zip(coordinates, read_curve())):
                x, y = map(float, point.split(","))
                self.assertAlmostEqual(x, 581 + i * 36.5)
                self.assertAlmostEqual((376 - y) / 4.8, data[column], delta=0.00011)
