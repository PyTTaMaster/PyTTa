"""
Tests for pytta.iso3744 with the equations of ISO 3744:1994. Each test
pins one rule.
"""
import unittest

import numpy as np

from pytta import iso3744


class TestISO3744(unittest.TestCase):

    def test_areas_of_the_measurement_surfaces(self):
        # Hemisphere of 2 m: 8 pi m2. Reference box of 1 m by 1 m by 1 m
        # at d = 1 m: a = b = 1,5 and c = 2, so S = 4 (2,25 + 3 + 3) = 33.
        self.assertAlmostEqual(iso3744.hemisphere_area(2.), 8 * np.pi)
        self.assertAlmostEqual(iso3744.parallelepiped_area(1., 1., 1.), 33.)
        with self.assertRaises(ValueError):
            iso3744.parallelepiped_area(1., 1., 1., d=0.1)

    def test_background_correction_has_three_ranges(self):
        # 20 dB above the noise: nothing. 10 dB: -10 lg(0,9) = 0,46 dB.
        # 6 dB: 1,26 dB. 3 dB: limited to 1,3 dB and not valid.
        K1, valid = iso3744.background_correction([80., 80., 80., 80.],
                                                  [60., 70., 74., 77.])
        np.testing.assert_allclose(K1, [0., 0.4576, 1.2563, 1.3], atol=1e-4)
        np.testing.assert_array_equal(valid, [True, True, True, False])

    def test_environmental_correction(self):
        # Equation (A.2): A = S gives 10 lg(5) = 6,99 dB, outside the
        # 2 dB of the method, and A = 10 S gives 1,46 dB. A room of
        # 200 m3 with T = 0,8 s has A = 0,16 200 / 0,8 = 40 m2.
        K2, valid = iso3744.environmental_correction(10., [10., 100.])
        np.testing.assert_allclose(K2, [6.9897, 1.4613], atol=1e-4)
        np.testing.assert_array_equal(valid, [False, True])
        self.assertAlmostEqual(iso3744.absorption_area(200., 0.8), 40.)

    def test_power_of_a_source_over_a_reflecting_plane(self):
        # A source of 100 dB re 1 pW on a hard floor gives
        # 100 - 10 lg(8 pi) = 86,0 dB on a hemisphere of 2 m. With the
        # background noise 10 dB below it at every microphone, the levels
        # read 0,41 dB more, and K1 takes that off again.
        S = iso3744.hemisphere_area(2.)
        source = 100 - 10 * np.log10(S)
        noise = source - 10
        measured = 10 * np.log10(10**(0.1 * source) + 10**(0.1 * noise))
        result = iso3744.sound_power_level(np.full((10, 1), measured),
                                           np.full((10, 1), noise), S)
        self.assertAlmostEqual(result['LW'][0], 100., places=1)
        self.assertTrue(result['valid'][0])
        quiet = iso3744.sound_power_level(np.full((10, 1), source),
                                          np.full((10, 1), source - 30), S)
        self.assertAlmostEqual(quiet['LW'][0], 100., places=10)


if __name__ == '__main__':
    unittest.main()
