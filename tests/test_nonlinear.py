"""
Tests for pytta.nonlinear, the synchronized swept sine of Novak et al.
(2015). The systems are simulated, so the higher harmonic responses are
known in magnitude and in phase. Each test pins one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import nonlinear

FS = 48000
# The sweep stops at 7 kHz so that the third harmonic of the simulated
# systems stays below half the sampling rate and does not alias.
F1, F2, DURATION = 20., 7000., 5.


def band(freq, low, high):
    return (freq >= low) & (freq <= high)


class TestSynchronizedSweep(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sweep = nonlinear.synchronized_sweep(F1, F2, DURATION, FS)
        cls.x = np.array(sweep.timeSignal[:, 0], dtype=float)

    def test_the_rate_holds_whole_periods_of_the_first_frequency(self):
        # 20 Hz to 7 kHz in about 5 s: L = round(20 * 5 / ln(350)) / 20.
        L, duration = nonlinear.sweep_rate(F1, F2, DURATION)
        self.assertAlmostEqual(L, 0.85, places=12)
        self.assertAlmostEqual(duration, 0.85 * np.log(350), places=12)
        self.assertEqual(self.x.size, int(duration * FS))

    def test_harmonics_of_a_polynomial_have_the_right_phase(self):
        # y = x + a2 x^2 + a3 x^3 with x = sin(phi):
        #   sin^2 = 1/2 - 1/2 cos(2 phi), sin^3 = 3/4 sin - 1/4 sin(3 phi),
        # so H1 = 1 + 3/4 a3, H2 = -j a2 / 2 and H3 = -a3 / 4.
        a2, a3 = 0.2, 0.1
        y = self.x + a2 * self.x**2 + a3 * self.x**3
        freq, H = nonlinear.harmonic_responses(y, F1, F2, DURATION,
                                               samplingRate=FS)
        inside = band(freq, 200, 6500)
        for n, expected in ((1, 1 + 0.75 * a3), (2, -0.5j * a2),
                            (3, -0.25 * a3)):
            error = np.max(np.abs(H[inside, n - 1, 0] - expected))
            print(f'\n  H{n}: largest error {error:.1e}')
            self.assertLess(error, 2e-3, n)

    def test_second_harmonic_through_a_filter(self):
        # The square of the sweep goes through a low-pass filter: the
        # response of the second harmonic is the one of the filter, at the
        # frequency of the harmonic, times -j / 2.
        b, a = ss.butter(2, 2000, fs=FS)
        y = self.x + ss.lfilter(b, a, self.x**2)
        freq, H = nonlinear.harmonic_responses(y, F1, F2, DURATION,
                                               numHarmonics=2,
                                               samplingRate=FS)
        inside = band(freq, 200, 12000)
        _, G = ss.freqz(b, a, freq[inside], fs=FS)
        np.testing.assert_allclose(H[inside, 1, 0], -0.5j * G, atol=3e-3)

    def test_outside_the_band_of_each_harmonic_is_nan(self):
        freq, H = nonlinear.harmonic_responses(self.x, F1, F2, DURATION,
                                               samplingRate=FS)
        # The fades of 20 ms cover a factor exp(0.02 / 0.85) = 1.024.
        self.assertTrue(np.all(np.isnan(H[freq < 3 * F1, 2, 0])))
        self.assertTrue(np.all(np.isnan(H[freq > 0.99 * F2, 0, 0])))
        self.assertFalse(np.any(np.isnan(H[band(freq, 62, 20500), 2, 0])))

    def test_an_impulse_response_longer_than_the_gap_raises(self):
        # Harmonics 3 and 4 are L ln(4 / 3) = 0.24 s apart.
        with self.assertRaises(ValueError):
            nonlinear.harmonic_responses(self.x, F1, F2, DURATION,
                                         irLength=0.3, samplingRate=FS)


if __name__ == '__main__':
    unittest.main()
