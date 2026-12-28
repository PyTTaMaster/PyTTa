"""
Tests for pytta.iec61260 with the limits of IEC 61260-1:2014. Each test
pins one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import iec61260
from pytta.classes.filter import OctFilter

G = 10**0.3


class TestIEC61260(unittest.TestCase):

    def test_exact_mid_band_frequencies(self):
        # Formula (2) for odd b and Formula (3) for even b.
        self.assertAlmostEqual(iec61260.exact_frequency(0, 3), 1000.)
        self.assertAlmostEqual(iec61260.exact_frequency(1, 3), 1258.925,
                               places=3)
        self.assertAlmostEqual(iec61260.exact_frequency(-3, 1), 125.893,
                               places=3)
        self.assertAlmostEqual(iec61260.exact_frequency(0, 2),
                               1000. * G**0.25)

    def test_limits_of_table_1_for_octave_bands(self):
        omega = [1., G**0.125, G**0.5, G, G**-2, G**3, G**-5]
        minimum, maximum = iec61260.acceptance_limits(omega, 1)
        np.testing.assert_allclose(
            minimum, [-0.4, -0.4, -0.4, 16.6, 40.5, 60., 70.])
        np.testing.assert_allclose(maximum[:3], [0.4, 0.5, 5.3])
        self.assertTrue(np.all(np.isinf(maximum[3:])))
        minimum, maximum = iec61260.acceptance_limits(omega, 2)
        np.testing.assert_allclose(
            minimum, [-0.6, -0.6, -0.6, 15.6, 39.5, 54., 60.])
        np.testing.assert_allclose(maximum[:3], [0.6, 0.7, 5.8])

    def test_breakpoints_of_one_third_octave_and_interpolation(self):
        # Annex F: the first breakpoint of a one-third-octave filter is
        # at 1,026 67, and at 0,974 02 on the low side. Between G and G^2
        # of the octave band the limit is linear in lg(f): 28,55 dB half
        # way.
        for omega in (1.02667, 0.97402):
            self.assertAlmostEqual(
                float(iec61260.acceptance_limits(omega, 1, 3)[1]), 0.5,
                places=3)
        self.assertAlmostEqual(
            float(iec61260.acceptance_limits(G**1.5, 1)[0]), 28.55)

    def test_default_filters_of_pytta_are_within_class_1(self):
        for fraction, bands in ((3, 31), (1, 11)):
            filters = OctFilter(4, fraction, 44100, 20, 20000, 1000, 10)
            report = iec61260.check_octfilter(filters)
            self.assertEqual(report['class'].size, bands)
            self.assertTrue(np.all(report['class'] == 1))
            self.assertGreater(np.min(report['margin1']), 0.)

    def test_weak_or_mistuned_filter_is_caught(self):
        # Order 2 is too shallow for either class in every band.
        shallow = iec61260.check_octfilter(
            OctFilter(2, 3, 44100, 20, 20000, 1000, 10))
        self.assertTrue(np.all(shallow['class'] == 0))
        # A good one-third-octave filter tuned 5 % too high crosses the
        # pass-band limit near its lower edge.
        edges = 1050. * np.array([G**(-1 / 6), G**(1 / 6)])
        sos = ss.butter(4, edges, btype='bp', output='sos', fs=44100)
        result = iec61260.check_filter(sos, 1000., 44100, 1, 3)
        self.assertFalse(result['passes'])
        self.assertLess(result['worstFrequency'], 1000.)
        tuned = ss.butter(4, 1000. * np.array([G**(-1 / 6), G**(1 / 6)]),
                          btype='bp', output='sos', fs=44100)
        self.assertTrue(iec61260.check_filter(tuned, 1000., 44100, 1,
                                              3)['passes'])


if __name__ == '__main__':
    unittest.main()
