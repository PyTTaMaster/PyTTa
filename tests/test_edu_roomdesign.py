"""
Tests for pytta.edu.roomdesign, the reverberation time formulas. Each test
pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import roomdesign


class TestRoomDesign(unittest.TestCase):

    def test_sabine_is_0161_volume_over_absorption(self):
        # 100 m3 with 16.1 m2 of absorption: 1 s. Air absorption that
        # doubles the denominator halves it.
        T = roomdesign.sabine(100., [100., 61.], [[0.1], [0.1]])
        np.testing.assert_allclose(T, [1.])
        T = roomdesign.sabine(100., [161.], [[0.1]], airAbsorption=0.04025)
        np.testing.assert_allclose(T, [0.5])

    def test_eyring_and_sabine_part_as_the_absorption_grows(self):
        # They differ by a / (-ln(1 - a)): 0.5 % at a = 0.01, 28 % at
        # a = 0.5, and with a = 1 Eyring gives zero and Sabine does not.
        for alpha in (0.01, 0.5):
            ratio = roomdesign.eyring(100., [100.], [[alpha]]) \
                / roomdesign.sabine(100., [100.], [[alpha]])
            np.testing.assert_allclose(ratio, alpha / -np.log(1 - alpha))
        self.assertEqual(roomdesign.eyring(100., [100.], [[1.]])[0], 0.)
        self.assertGreater(roomdesign.sabine(100., [100.], [[1.]])[0], 0.)

    def test_arau_is_eyring_when_the_absorption_is_even(self):
        # The same coefficient on the six surfaces: the three factors are
        # the Eyring time, with 0.16 in place of 0.161.
        dims = (8., 6., 3.)
        even = roomdesign.arau(dims, [[0.2]] * 6)
        areas = [18., 18., 24., 24., 48., 48.]
        expected = roomdesign.eyring(144., areas, [[0.2]] * 6) * 0.16 / 0.161
        np.testing.assert_allclose(even, expected)

    def test_arau_is_longer_with_the_absorption_on_one_surface(self):
        # The same total absorption, all of it on the ceiling: Eyring does
        # not change, and Arau-Puchades is longer, because the sound
        # between the hard walls is not absorbed.
        times = roomdesign.shoebox((8., 6., 3.), [0.02], [0.9], [0.02])
        self.assertGreater(times['arau'][0], 1.5 * times['eyring'][0])
        self.assertAlmostEqual(times['volume'], 144.)
        self.assertAlmostEqual(times['surface'], 180.)

    def test_materials_by_name(self):
        # Coefficients of the table, and an unknown name with the list.
        T = roomdesign.sabine(144., [48.], ['mineral fibre ceiling tile'])
        np.testing.assert_allclose(T[2], 0.161 * 144 / (48 * 0.81))
        with self.assertRaises(ValueError) as error:
            roomdesign.sabine(144., [48.], ['velvet'])
        self.assertIn('carpet on concrete', str(error.exception))

    def test_designer_follows_its_controls(self):
        demo = roomdesign.RoomDesigner(show=False)
        hard = demo.times()['sabine'][3]
        demo.set('ceiling', 'mineral fibre ceiling tile')
        treated = demo.times()
        self.assertLess(treated['sabine'][3], 0.4 * hard)
        self.assertGreater(treated['arau'][3], treated['eyring'][3])
        demo.set(length=16.)
        self.assertAlmostEqual(demo.times()['volume'], 16 * 6 * 3)
        demo.close()


if __name__ == '__main__':
    unittest.main()
