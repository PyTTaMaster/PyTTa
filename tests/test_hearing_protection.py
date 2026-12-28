"""
Tests for pytta.hearing_protection. The reference spectra are checked
against the numbers that the sources state, and the methods against their
worked examples. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import hearing_protection as hp


class TestHearingProtection(unittest.TestCase):

    def test_assumed_protection_value_by_performance(self):
        # Mean 30 dB and standard deviation 5 dB: 25 dB for 84 %, 25.8 for
        # 80 % and 20 for 98 % of the wearers.
        values = [hp.apv([30.], [5.], p)[0] for p in (84, 80, 98)]
        np.testing.assert_allclose(values, [25., 25.8, 20.])

    def test_octave_band_method_with_a_flat_protector(self):
        # 20 dB in every band take 20 dB off the A-weighted level.
        levels = np.array([80., 85., 90., 92., 90., 88., 84., 78.])
        A = np.array([-26.2, -16.1, -8.6, -3.2, 0., 1.2, 1., -1.1])
        LA = 10 * np.log10(np.sum(10 ** (0.1 * (levels + A))))
        self.assertAlmostEqual(
            hp.octave_band_method(levels, np.full(8, 20.)), LA - 20)

    def test_single_numbers_of_a_flat_protector(self):
        # The reference noise of the SNR has 100 dB(C) and 98.5 dB(A), so
        # 20 dB in every band give SNR = 100 - 78.5 = 21.5 dB, and NRRsf
        # is 5 dB less. The pink noise of the NRR has 107.9 dB(C) and
        # 107.0 dB(A) from 125 Hz, so 20 dB after two standard deviations
        # give NRR = 107.9 - 3 - 87.0 = 18.0 dB.
        flat, none = np.full(8, 20.), np.zeros(8)
        self.assertAlmostEqual(hp.snr(flat, none), 21.51, places=2)
        self.assertAlmostEqual(hp.nrr_sf(flat, none), 16.51, places=2)
        self.assertAlmostEqual(hp.nrr(flat[1:], none[1:]), 17.97, places=2)
        # A standard deviation of 3 dB costs 3 dB of SNR and 6 dB of NRR.
        self.assertAlmostEqual(hp.snr(flat, none + 3), 18.51, places=2)
        self.assertAlmostEqual(hp.nrr(flat[1:], none[1:] + 3), 11.97,
                               places=2)

    def test_hml_method_in_its_two_ranges(self):
        # Bies et al. (2017), Example 2.7: 102 dB(A) and 107 dB(C) with
        # H = 33, M = 31 and L = 30 give PNR = 30.6 dB and 71.4 dB(A).
        # With a difference of 1 dB the H value comes in: 31 + 0.5.
        protected, PNR = hp.hml_method(102., 107., 33., 31., 30.)
        self.assertAlmostEqual(PNR, 30.625)
        self.assertAlmostEqual(protected, 71.375)
        self.assertAlmostEqual(hp.hml_method(100., 101., 33., 31., 30.)[1],
                               31.5)

    def test_single_number_methods(self):
        # 95 dB(C) with SNR 16 leave 79 dB(A). An NRR of 17 leaves
        # 78 dB(A) from 95 dB(C), and 80 dB(A) from 90 dB(A).
        self.assertEqual(hp.snr_method(95., 16.), 79.)
        self.assertEqual(hp.nrr_method(95., 17.), 78.)
        self.assertEqual(hp.nrr_method(90., 17., 'A'), 80.)


if __name__ == '__main__':
    unittest.main()
