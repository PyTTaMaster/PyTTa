"""
Tests for pytta.hearing. The thresholds are those of ISO 389-7:2005,
Table 1. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import hearing


class TestHearing(unittest.TestCase):

    def test_thresholds_of_iso_389_7(self):
        np.testing.assert_allclose(
            hearing.threshold([20., 1000., 4000., 18000.]),
            [78.5, 2.4, -5.4, 73.2])
        np.testing.assert_allclose(
            hearing.threshold([315., 1000., 4000., 16000.], 'diffuse'),
            [8.4, 0.8, -3.8, 43.7])
        # No diffuse-field value at 18 kHz, and nothing outside the table.
        self.assertTrue(np.isnan(hearing.threshold(18000., 'diffuse')))
        self.assertTrue(np.all(np.isnan(hearing.threshold([10., 20000.]))))
        # Between 1 kHz (2,4) and 1,25 kHz (3,5).
        self.assertTrue(2.4 < hearing.threshold(1100.) < 3.5)

    def test_contour_passes_through_its_phon_at_1_kHz(self):
        for phon in (20., 40., 60., 80., 90.):
            frequency, level = hearing.equal_loudness_contour(phon)
            self.assertEqual(frequency.size, 29)
            self.assertAlmostEqual(level[frequency == 1000.][0], phon,
                                   delta=0.05)

    def test_lowest_contour_is_the_threshold(self):
        # The formula is built so that the contour of the threshold at
        # 1 kHz, 2,4 phon, is the threshold at every frequency.
        frequency, level = hearing.equal_loudness_contour(2.4)
        np.testing.assert_allclose(level, hearing.threshold(frequency),
                                   atol=0.05)

    def test_bass_needs_more_level_and_less_so_when_loud(self):
        # 40 phon needs 64,4 dB at 100 Hz. From 40 to 80 phon the level
        # at 100 Hz rises 28 dB and not 40: the contours get flatter.
        low = hearing.equal_loudness_contour(40.)[1][7]
        high = hearing.equal_loudness_contour(80.)[1][7]
        self.assertAlmostEqual(low, 64.4, delta=0.05)
        self.assertAlmostEqual(high - low, 28.1, delta=0.1)

    def test_loudness_level_inverts_the_contour(self):
        frequency, level = hearing.equal_loudness_contour(60.)
        np.testing.assert_allclose(
            hearing.loudness_level(level, frequency), 60., atol=0.1)
        # Below the threshold there is no loudness level.
        self.assertTrue(np.isnan(hearing.loudness_level(10., 100.)[0]))
        with self.assertRaises(ValueError):
            hearing.loudness_level(60., 440.)

    def test_ten_phon_more_is_twice_the_sone(self):
        np.testing.assert_allclose(hearing.phon_to_sone([40., 50., 70.]),
                                   [1., 2., 8.])
        np.testing.assert_allclose(hearing.sone_to_phon([1., 4.]),
                                   [40., 60.])


if __name__ == '__main__':
    unittest.main()
