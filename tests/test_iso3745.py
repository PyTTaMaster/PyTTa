"""
Tests for pytta.iso3745 with the equations of ISO 3745:2003. Each test
pins one rule.
"""
import unittest

import numpy as np

from pytta import iso3745


class TestISO3745(unittest.TestCase):

    def test_background_correction_at_each_microphone(self):
        # 25 dB above the noise: nothing. 15 dB: -10 lg(1 - 10^-1,5) =
        # 0,14 dB. 10 dB: 0,46 dB. 8 dB: limited to 0,5 dB, and an upper
        # limit.
        K1, limited = iso3745.background_correction(
            [80., 80., 80., 80.], [55., 65., 70., 72.])
        np.testing.assert_allclose(K1, [0., 0.1396, 0.4576, 0.5],
                                   atol=1e-4)
        np.testing.assert_array_equal(limited, [False, False, False, True])

    def test_surface_level_with_and_without_partial_areas(self):
        # 60 and 70 dB on equal areas give 67,40 dB. With three quarters
        # of the surface at 60 dB: 10 lg(0,75 x 1e6 + 0,25 x 1e7) = 65,12.
        np.testing.assert_allclose(
            iso3745.surface_level([[60.], [70.]]), [67.404], atol=1e-3)
        np.testing.assert_allclose(
            iso3745.surface_level([[60.], [70.]], areas=[3., 1.]),
            [65.119], atol=1e-3)

    def test_meteorological_corrections(self):
        # At 23 degrees and 101,325 kPa: C2 = 0 and
        # C1 = -5 lg(313,15 / 296,15) = -0,12 dB. At 900 hPa and 20
        # degrees both are positive: the air is thinner.
        C1, C2 = iso3745.meteorological_corrections()
        self.assertAlmostEqual(C1, -5 * np.log10(313.15 / 296.15))
        self.assertAlmostEqual(C1, -0.121, places=3)
        self.assertAlmostEqual(C2, 0.)
        C1, C2 = iso3745.meteorological_corrections(90000., 20.)
        self.assertAlmostEqual(
            C1, -10 * np.log10(90000. / 101325. * np.sqrt(313.15 / 293.15)))
        self.assertAlmostEqual(
            C2, -15 * np.log10(90000. / 101325. * 296.15 / 293.15))
        self.assertGreater(C1, 0.)
        self.assertGreater(C2, 0.)

    def test_power_from_a_sphere_and_from_a_hemisphere(self):
        # The same level on a sphere and on a hemisphere of the same
        # radius: the sphere has twice the area and 3,01 dB more power.
        # With 80 dB at 2 m in an anechoic room at the reference
        # conditions: 80 + 10 lg(16 pi) - 0,12 = 96,89 dB.
        levels = np.full((20, 1), 80.)
        quiet = np.full((20, 1), 40.)
        free = iso3745.sound_power_level(levels, quiet, 2., 'anechoic')
        half = iso3745.sound_power_level(levels, quiet, 2.)
        self.assertAlmostEqual(free['LW'][0], 96.89, places=2)
        self.assertAlmostEqual(free['LW'][0] - half['LW'][0], 3.0103,
                               places=4)
        self.assertFalse(free['upperLimit'][0])
        noisy = iso3745.sound_power_level(levels, np.full((20, 1), 75.), 2.)
        self.assertTrue(noisy['upperLimit'][0])
        with self.assertRaises(ValueError):
            iso3745.sound_power_level(levels, quiet, 2., temperature=35.)


if __name__ == '__main__':
    unittest.main()
