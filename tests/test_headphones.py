"""
Tests for pytta.headphones. Each test pins one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import headphones

FS = 48000


class TestHeadphones(unittest.TestCase):

    def test_sensitivity_and_voltage(self):
        # 100 dB at 1 mW into 32 ohm: 10 lg(1000 / 32) = 14.95 dB more
        # at 1 V. 94 dB then need 10^((94 - 114.95) / 20) = 89.7 mV.
        perVolt = headphones.per_milliwatt_to_per_volt(100., 32.)
        self.assertAlmostEqual(float(perVolt), 114.949, places=3)
        self.assertAlmostEqual(
            float(headphones.voltage_for_level(94., perVolt)), 0.0897,
            places=4)
        # 105 dB measured with 0.5 V is 111.02 dB at 1 V.
        self.assertAlmostEqual(float(headphones.sensitivity(105., 0.5)),
                               111.02, places=2)

    def test_average_over_placements(self):
        # 80 and 90 dB average in energy to 87.40 dB, and their standard
        # deviation is 7.07 dB; where the placements agree it is zero.
        mean, deviation = headphones.average_response([[70., 80.],
                                                       [70., 90.]])
        np.testing.assert_allclose(mean, [70., 87.404], atol=1e-3)
        np.testing.assert_allclose(deviation, [0., 7.071], atol=1e-3)
        with self.assertRaises(ValueError):
            headphones.average_response([[70., 80.]])

    def test_correction_does_not_fill_a_notch(self):
        # Flat at 0 dB with a peak of 8 dB at 3 kHz and a notch of 25 dB
        # at 8 kHz: the peak is cut in full, the notch gets the 6 dB
        # allowed, and outside the band the gain is held.
        frequency = np.array([10., 100., 1000., 3000., 8000., 12000.,
                              20000.])
        level = np.array([-15., 0., 0., 8., -25., 0., -30.])
        gain = headphones.equalization(frequency, level)
        np.testing.assert_allclose(gain, [0., 0., 0., -8., 6., 0., 0.])

    def test_gain_is_zero_at_the_reference_frequency(self):
        # A response 10 dB up everywhere is a matter of level, not of
        # shape.
        frequency = np.array([100., 1000., 10000.])
        np.testing.assert_allclose(
            headphones.equalization(frequency, [10., 10., 13.]),
            [0., 0., -3.])
        np.testing.assert_allclose(
            headphones.equalization(frequency, [10., 10., 13.],
                                    referenceFrequency=None),
            [-10., -10., -13.])

    def test_filter_has_the_gain_and_starts_at_once(self):
        frequency = np.array([20., 200., 1000., 3000., 6000., 20000.])
        gain = np.array([0., 0., 0., -8., 4., 0.])
        taps = headphones.equalization_filter(frequency, gain, FS)
        self.assertEqual(taps.size, 1024)
        _, response = ss.freqz(taps, 1, frequency[1:5], fs=FS)
        np.testing.assert_allclose(20 * np.log10(np.abs(response)),
                                   gain[1:5], atol=0.3)
        # Minimum phase: the largest sample is at the very start, and
        # almost all the energy is in the first tenth.
        self.assertLess(np.argmax(np.abs(taps)), 4)
        self.assertGreater(np.sum(taps[:102]**2) / np.sum(taps**2), 0.999)


if __name__ == '__main__':
    unittest.main()
