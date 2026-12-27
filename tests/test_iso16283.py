"""
Tests for pytta.iso16283 with the formulas of ISO 16283-1:2014 and of
ISO/DIS 16283-2. The expected numbers were worked out by hand from the
formulas. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import iso16283


class TestISO16283(unittest.TestCase):

    def test_levels_are_averaged_in_energy(self):
        # Formula (9): 60 and 70 dB give 10 lg((1e6 + 1e7) / 2) = 67,40 dB,
        # and not the 65 dB of the arithmetic mean.
        L = iso16283.energy_average([[60.0], [70.0]])
        np.testing.assert_allclose(L, [67.404], atol=1e-3)

    def test_background_correction_has_three_ranges(self):
        # 9.2: 12 dB above the noise, no correction; 8 dB above,
        # 10 lg(10^5 - 10^4,2) = 49,25 dB; 5 dB and 6 dB above, 1,3 dB off
        # and at the limit. The levels are reduced to one decimal first.
        L, atLimit = iso16283.background_correction(
            [50.04, 50.04, 50.0, 50.0], [38.04, 42.04, 45.0, 44.0])
        np.testing.assert_allclose(L, [50.0, 49.251, 48.7, 48.7], atol=1e-3)
        np.testing.assert_array_equal(atLimit, [False, False, True, True])

    def test_low_frequency_level_weighs_the_corner_once_in_three(self):
        # 8.4: the highest corner of each loudspeaker position, positions
        # averaged in energy (Formula 12), then Formula (13) with L = 60:
        # 10 lg((10^6,9 + 2 10^6) / 3) = 65,20 dB.
        corners = [[[66.0], [69.0]], [[69.0], [61.0]]]
        LCorner = iso16283.corner_level(corners)
        np.testing.assert_allclose(LCorner, [69.0])
        np.testing.assert_allclose(
            iso16283.low_frequency_level([60.0], LCorner), [65.204],
            atol=1e-3)

    def test_airborne_quantities(self):
        # D = 80 - 30 = 50 dB. With T = 1 s, DnT = 50 + 10 lg(2) = 53,01.
        # With V = 50 m3 and T = 0,8 s, A = 0,16 50 / 0,8 = 10 m2, so a
        # partition of 10 m2 has R' = D. Two loudspeaker positions with
        # 50 and 56 dB combine to 52,04 dB (Formula 6), and the third
        # octaves 50, 53 and 56 dB to an octave of 52,33 dB (Formula 15).
        np.testing.assert_allclose(
            iso16283.standardized_level_difference(80, 30, 1.0), 53.0103,
            atol=1e-4)
        np.testing.assert_allclose(
            iso16283.apparent_reduction_index(80, 30, 10, 50, 0.8), 50.0)
        np.testing.assert_allclose(
            iso16283.combine_positions([[50.0], [56.0]]), [52.037],
            atol=1e-3)
        np.testing.assert_allclose(
            iso16283.to_octave([50.0, 53.0, 56.0]), [52.335], atol=1e-3)

    def test_impact_quantities(self):
        # A = 10 m2 leaves L'n = Li, and T = 1 s takes 10 lg(2) off L'nT.
        np.testing.assert_allclose(
            iso16283.normalized_impact_level(60, 50, 0.8), 60.0)
        np.testing.assert_allclose(
            iso16283.standardized_impact_level(60, 1.0), 56.9897, atol=1e-4)


    def test_facade_quantities(self):
        # ISO/DIS 16283-3. Outdoors 85 dB at 2 m and 50 dB indoors:
        # D2m = 35 dB, and with T = 1 s, D2m,nT = 38,01 dB. In a room of
        # 50 m3 with T = 0,8 s, A = 10 m2, so D2m,n = D2m. With 88 dB on
        # the surface of a window of 2,5 m2: R'45 = 88 - 50 +
        # 10 lg(0,25) - 1,5 = 30,48 dB with a loudspeaker, and 1,5 dB
        # less with road traffic.
        np.testing.assert_allclose(
            iso16283.facade_level_difference(85., 50.), 35.)
        np.testing.assert_allclose(
            iso16283.facade_level_difference(85., 50., T=1.), 38.0103,
            atol=1e-4)
        np.testing.assert_allclose(
            iso16283.facade_normalized_level_difference(85., 50., 50., 0.8),
            35.)
        loudspeaker = iso16283.facade_reduction_index(88., 50., 2.5, 50.,
                                                      0.8)
        np.testing.assert_allclose(loudspeaker, 30.4794, atol=1e-4)
        np.testing.assert_allclose(
            iso16283.facade_reduction_index(88., 50., 2.5, 50., 0.8,
                                            'traffic'), loudspeaker - 1.5)
        with self.assertRaises(ValueError):
            iso16283.facade_reduction_index(88., 50., 2.5, 50., 0.8, 'rail')


if __name__ == '__main__':
    unittest.main()
