"""
Tests for pytta.strength with the equations of ISO 3382-1:2009, A.2.1.
Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import strength


class TestStrength(unittest.TestCase):

    def test_exposure_level_of_one_pascal_for_one_second(self):
        # p = 1 Pa during 1 s: 10 lg(1 / (4e-10 x 1)) = 93,98 dB, and
        # 3,01 dB more for 2 s.
        fs = 8000
        self.assertAlmostEqual(strength.exposure_level(np.ones(fs), fs),
                               93.98, places=2)
        self.assertAlmostEqual(strength.exposure_level(np.ones(2 * fs), fs),
                               96.99, places=2)

    def test_reference_from_a_free_field(self):
        # At 5 m the level is 20 lg(10 / 5) = 6,02 dB above the level at
        # 10 m. Levels of 80 and 90 dB around the source average in
        # energy to 87,40 dB.
        self.assertAlmostEqual(strength.reference_free_field(80., 5.),
                               73.979, places=3)
        self.assertAlmostEqual(
            strength.reference_free_field([80., 90.], 10.), 87.404,
            places=3)
        with self.assertRaises(ValueError):
            strength.reference_free_field(80., 2.)

    def test_reference_from_a_reverberation_room(self):
        # 200 m3 with T = 5 s: A = 6,4 m2, and
        # 100 + 10 lg(6,4) - 37 = 71,06 dB.
        self.assertAlmostEqual(
            strength.reference_reverberation_room(100., 200., 5.), 71.062,
            places=3)

    def test_strength_from_two_impulse_responses(self):
        # The same source, measured at 5 m in a free field and in a room
        # where the response has twice the pressure: 6,02 dB from the
        # room and 6,02 dB from taking the reference to 10 m.
        fs = 8000
        free = np.zeros(fs)
        free[100] = 0.01
        room = 2 * free
        G = strength.strength(
            strength.exposure_level(room, fs),
            strength.reference_free_field(strength.exposure_level(free, fs),
                                          5.))
        self.assertAlmostEqual(G, 12.041, places=3)

    def test_strength_from_power_and_in_a_diffuse_field(self):
        # Equation (A.9): 70 dB from a source of 95 dB re 1 pW is G = 6.
        # A hall of 10 000 m3 with T = 2 s: 10 lg(2 / 10 000) + 45 = 7,97,
        # which is also what (A.9) gives for the diffuse field level
        # LW + 10 lg(4 / A).
        self.assertEqual(strength.strength_from_power(70., 95.), 6.)
        G = strength.diffuse_field_strength(10000., 2.)
        self.assertAlmostEqual(G, 7.97, places=2)
        A = 0.16 * 10000. / 2.
        self.assertAlmostEqual(
            strength.strength_from_power(95. + 10 * np.log10(4 / A), 95.),
            G, delta=0.03)


if __name__ == '__main__':
    unittest.main()
