"""
Tests for pytta.noise_criteria, the NC, NR and RC ratings of room noise.
Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import noise_criteria as nc


class TestNoiseCriteria(unittest.TestCase):

    def test_nc_is_the_lowest_curve_not_exceeded(self):
        # A spectrum on the NC 40 curve of NBR 10152:1987, Table 2, rates
        # 40. With 47 dB at 500 Hz, between the 45 dB of NC 40 and the
        # 49 dB of NC 45, that band alone takes it to 42.5, so NC 43. With
        # the 1 dB of tolerance of the standard it stays in NC 42.
        curve = nc.nc_curve(40)
        np.testing.assert_array_equal(curve,
                                      [64, 57, 50, 45, 41, 39, 38, 37])
        self.assertEqual(nc.nc_rating(curve), (40., 63.))
        curve[3] = 47.
        self.assertEqual(nc.nc_rating(curve), (43., 500.))
        self.assertEqual(nc.nc_rating(curve, tolerance=1.)[0], 42.)

    def test_nc_outside_the_table(self):
        # Below NC 15 the rating is 15, and above NC 70 it has no number.
        self.assertEqual(nc.nc_rating(np.zeros(8))[0], 15.)
        self.assertEqual(nc.nc_rating(np.full(8, 90.))[0], np.inf)
        # With two bands only: 31 dB is NC 25 at 500 Hz and NC 30 at 1 kHz.
        self.assertEqual(nc.nc_rating([31., 31.], bands=[500, 1000]),
                         (30., 1000.))

    def test_nr_curve_and_rating(self):
        # L = a + b NR: NR 40 has 67.1 dB at 63 Hz and 40 dB at 1 kHz. A
        # spectrum on the curve rates NR 40, and 3 dB more at 250 Hz takes
        # it to 40 + 3 / 0.93 = 43.2, so NR 44.
        curve = nc.nr_curve(40)
        self.assertAlmostEqual(curve[1], 67.1)
        self.assertAlmostEqual(curve[5], 40.0)
        self.assertEqual(nc.nr_rating(curve)[0], 40.)
        curve[3] += 3
        self.assertEqual(nc.nr_rating(curve), (44., 250.))

    def test_rc_number_and_balance(self):
        # A spectrum with -5 dB per octave and 40 dB at 1 kHz is RC 40(N).
        # 6 dB more at 125 Hz makes it rumbly, and 4 dB more at 4 kHz
        # makes it hissy. The limits are above 5 dB and above 3 dB.
        neutral = nc.rc_curve(40)
        self.assertEqual(neutral[0], 70.)
        self.assertEqual(nc.rc_rating(neutral), (40, 'N'))
        for band, more, balance in ((3, 6., 'R'), (3, 5., 'N'),
                                    (8, 4., 'H'), (8, 3., 'N')):
            spectrum = neutral.copy()
            spectrum[band] += more
            self.assertEqual(nc.rc_rating(spectrum), (40, balance))


if __name__ == '__main__':
    unittest.main()
