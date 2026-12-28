"""
Tests for pytta.masking, the power spectrum model with roex filters.
Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import masking
from pytta.gammatone import erb


class TestMasking(unittest.TestCase):

    def test_roex_filter_has_the_erb_of_the_auditory_filter(self):
        frequency = np.linspace(0., 4000., 400001)
        W = masking.roex(frequency, 1000.)
        self.assertEqual(W[frequency == 1000.][0], 1.)
        self.assertAlmostEqual(np.trapz(W, frequency), float(erb(1000.)),
                               delta=0.01)
        # One ERB away, with p = 30.1: (1 + pg) exp(-pg) = 0.0915.
        self.assertAlmostEqual(
            float(masking.roex(1000. + erb(1000.), 1000.)), 0.0915,
            places=3)

    def test_tone_in_white_noise_is_at_the_critical_ratio(self):
        # N0 = 40 dB: 40 + 10 lg(132.7) + 10 lg(0.4) = 57.25 dB at 1 kHz.
        expected = 40 + 10 * np.log10(132.7) + 10 * np.log10(0.4)
        self.assertAlmostEqual(
            float(masking.critical_ratio_threshold(40., 1000.)), expected)
        self.assertAlmostEqual(expected, 57.25, places=2)
        noise = np.linspace(1., 8000., 80000)
        np.testing.assert_allclose(
            masking.masked_threshold(1000., noise, np.full(noise.size, 40.)),
            expected, atol=0.01)

    def test_noise_away_from_the_tone_masks_less(self):
        # The same noise only above 2 kHz leaves a 1 kHz tone more than
        # 40 dB lower.
        noise = np.linspace(1., 8000., 80000)
        level = np.where(noise > 2000., 40., -200.)
        self.assertLess(masking.masked_threshold(1000., noise, level)[0],
                        57.25 - 40)

    def test_notched_noise_follows_the_integral_of_the_filter(self):
        # Closed form against the numerical integral, for three notches.
        noise = np.linspace(1., 4000., 400000)
        for notch in (0., 0.1, 0.3):
            g = np.abs(noise - 2000.) / 2000.
            level = np.where((g >= notch) & (g <= 0.8), 30., -300.)
            np.testing.assert_allclose(
                masking.notched_noise_threshold(notch, 30., 2000.),
                masking.masked_threshold(2000., noise, level)[0], atol=0.02)
        # A notch of one tenth of the centre frequency to each side
        # lowers the threshold at 2 kHz by 10 lg(2 / ((2 + pg) exp(-pg)))
        # with pg = 3.32: 10.2 dB.
        drop = masking.notched_noise_threshold(0., 30., 2000.) \
            - masking.notched_noise_threshold(0.1, 30., 2000.)
        self.assertAlmostEqual(float(drop), 10.2, delta=0.1)

    def test_masking_pattern_of_a_tone(self):
        # At the masker the threshold is its level less 4 dB, and it
        # falls to both sides.
        frequency = np.array([700., 1000., 1300.])
        pattern = masking.masking_pattern(1000., 80., frequency)
        self.assertAlmostEqual(pattern[1], 80 + 10 * np.log10(0.4))
        self.assertLess(pattern[0], pattern[1] - 20)
        self.assertLess(pattern[2], pattern[1] - 20)


if __name__ == '__main__':
    unittest.main()
