"""
Tests for pytta.frf, the frequency response estimators. The system is a
known filter, with noise added at its output or at its input. Each test
pins one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import frf

FS = 8000
B, A = ss.butter(2, 1000, fs=FS)


def measure(inputNoise=0., outputNoise=0., seed=0, seconds=120):
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(seconds * FS)
    clean = ss.lfilter(B, A, source)
    x = source + inputNoise * rng.standard_normal(source.size)
    y = clean + outputNoise * rng.standard_normal(source.size)
    return x, y


def band(result, low=100, high=600):
    inside = (result['frequency'] >= low) & (result['frequency'] <= high)
    _, true = ss.freqz(B, A, result['frequency'][inside], fs=FS)
    return inside, true


class TestFRF(unittest.TestCase):

    def test_clean_measurement_gives_the_filter(self):
        result = frf.transfer_function(*measure(), FS)
        inside, true = band(result)
        np.testing.assert_allclose(result['H'][inside], true, atol=5e-3)
        self.assertGreater(np.min(result['coherence'][inside]), 0.999)

    def test_output_noise_biases_H2_and_not_H1(self):
        # Noise of the size of the signal at the output: the coherence in
        # the passband is 0.5, H1 is right and H2 is 1 / 0.5 too high.
        x, y = measure(outputNoise=1.)
        h1 = frf.transfer_function(x, y, FS, estimator='H1')
        h2 = frf.transfer_function(x, y, FS, estimator='H2')
        inside, true = band(h1)
        coherence = np.mean(h1['coherence'][inside])
        self.assertAlmostEqual(coherence, 0.5, delta=0.03)
        self.assertAlmostEqual(
            np.mean(np.abs(h1['H'][inside]) / np.abs(true)), 1., delta=0.02)
        self.assertAlmostEqual(
            np.mean(np.abs(h2['H'][inside]) / np.abs(true)), 1 / coherence,
            delta=0.06)

    def test_input_noise_biases_H1_and_not_H2(self):
        # The same noise at the input: H1 is too low by the coherence, H2
        # is right, and Hv is between the two.
        x, y = measure(inputNoise=1.)
        ratios = {}
        for estimator in ('H1', 'H2', 'Hv'):
            result = frf.transfer_function(x, y, FS, estimator=estimator)
            inside, true = band(result)
            ratios[estimator] = np.mean(np.abs(result['H'][inside])
                                        / np.abs(true))
        self.assertAlmostEqual(ratios['H1'], 0.5, delta=0.03)
        self.assertAlmostEqual(ratios['H2'], 1., delta=0.03)
        self.assertTrue(ratios['H1'] < ratios['Hv'] < ratios['H2'])

    def test_random_error_matches_the_spread_of_repeated_measurements(self):
        # Coherence 0.5 and 29 blocks of 4096 samples in 15 s: the formula
        # gives (0.5 / (2 x 29 x 0.5))^(1/2) = 13 %. Forty measurements
        # spread by about that, a little less because the overlapping
        # blocks add information.
        magnitudes = []
        for seed in range(40):
            result = frf.transfer_function(
                *measure(outputNoise=1., seed=seed, seconds=15), FS)
            inside, true = band(result, 300, 400)
            magnitudes.append(np.abs(result['H'][inside]) / np.abs(true))
        spread = np.mean(np.std(magnitudes, axis=0))
        predicted = frf.random_error(0.5, result['numAverages'])
        self.assertEqual(result['numAverages'], 29)
        self.assertAlmostEqual(predicted, 0.1313, places=4)
        self.assertTrue(0.6 * predicted < spread < 1.1 * predicted)

    def test_averages_needed_for_an_error(self):
        # (1 - g2) / (2 g2 e^2): 23 averages for 5 % with a coherence of
        # 0.9, and 200 with 0.5.
        self.assertEqual(frf.averages_needed(0.9, 0.05), 23.)
        self.assertEqual(frf.averages_needed(0.5, 0.05), 200.)
        self.assertAlmostEqual(frf.random_error(0.5, 200), 0.05)


if __name__ == '__main__':
    unittest.main()
