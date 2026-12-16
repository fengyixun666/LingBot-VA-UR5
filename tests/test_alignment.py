from math import nan
import unittest

from adapter.actions import CHANNELS, Quantiles, active_slots, chunk_sizes, training_slots, trim_bounds


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.stats = Quantiles((.3, -.4, .2, 0), (.6, .1, .65, 255))
        self.row = (.45, -.1, .4, 127)

    def test_normalize_before_selecting_targets(self):
        slots = training_slots([self.row] * 29, self.stats)
        self.assertEqual(len(slots), 32)
        self.assertEqual(slots[:4], (slots[0],) * 4)
        self.assertEqual(slots[0][0], -1.5)
        self.assertAlmostEqual(slots[0][1], .6, places=5)
        self.assertEqual(slots[0][28], -1)
        self.assertEqual(slots[4], self.stats.normalize(self.row))
        self.assertEqual(len(active_slots(slots[:16], first=True)), 12)
        self.assertEqual(len(active_slots(slots[16:], first=False)), 16)
        for x in slots:
            self.assertTrue(all(v == 0 for i, v in enumerate(x) if i not in CHANNELS))

    def test_trailing_frame_is_observation_only(self):
        slots = training_slots([self.row] * 12 + [(0, 0, 0, 0)], self.stats)
        self.assertEqual(slots[-1], self.stats.normalize(self.row))
        self.assertEqual(len(slots), 16)

    def test_real_held_out_lengths(self):
        # Raw frame count, calls and channels are different units.
        self.assertEqual(chunk_sizes(617), (12,) + (16,) * 37 + (12,))
        self.assertEqual(chunk_sizes(749), (12,) + (16,) * 46)
        self.assertEqual(sum(chunk_sizes(1021)), 1020)
        self.assertEqual(len(chunk_sizes(1021)), 64)
        for n in range(5, 1100, 4):
            self.assertEqual(sum(chunk_sizes(n)), n - 1)

    def test_trim_uses_gripper_motion(self):
        rows = [(0, 0, 0, 0)] * 11 + [(0, 0, 0, 1)] * 14
        self.assertEqual(trim_bounds(rows), (7, 16))
        with self.assertRaises(ValueError):
            trim_bounds(rows[:10])

    def test_invalid_or_nonfinite_inputs(self):
        for n in [0, 1, 4, 30, 5.0]:
            with self.assertRaises(ValueError):
                chunk_sizes(n)
        with self.assertRaises(ValueError):
            Quantiles((0,)*4, (1, 1, 1, 0))
        with self.assertRaises(ValueError):
            training_slots([self.row] * 4 + [(0, nan, 0, 0)], self.stats)
        with self.assertRaises(ValueError):
            active_slots([(0,)*30] * 12, first=True)

    def test_statistics_scatter(self):
        high = self.stats.as_norm_stat()["norm_stat"]["q99"]
        self.assertEqual((len(high), high[28], high[29]), (30, 255, 0))
