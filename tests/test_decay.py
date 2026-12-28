"""
Tests for pytta.decay, the decay model with several slopes of Xiang et al.
(2011). The curves have known decay times, amplitudes and noise. Each test
pins one rule.
"""
import unittest

import numpy as np

from pytta import decay


class TestDecayModel(unittest.TestCase):

    def test_one_slope_falls_60_dB_in_its_decay_time(self):
        # c = 6 ln(10). With t_K far away the truncation term vanishes.
        t = np.array([0.0, 0.8, 40.0])
        curve = decay.decay_model(t, 0.8, 1.0)
        self.assertAlmostEqual(10 * np.log10(curve[1] / curve[0]), -60.0,
                               places=6)

    def test_schroeder_curve_of_an_exponential_is_the_model(self):
        # Backward integration of exp(-c t / T) from t to t_K.
        fs, T = 8000, 0.5
        t = np.arange(fs) / fs
        ir = np.exp(-0.5 * 6 * np.log(10) * t / T)
        time, curve = decay.schroeder_curve(ir, fs)
        model = decay.decay_model(time, T, 1.0)
        np.testing.assert_allclose(curve[:, 0], model / model[0], atol=2e-3)

    def test_two_slopes_and_noise_are_recovered(self):
        # Second slope 25 dB below the first, noise 60 dB below.
        t = np.arange(0, 3, 1e-3)
        curve = decay.decay_model(t, [0.4, 2.0], [1.0, 10 ** -2.5], 1e-6)
        fit = decay.multislope(t, curve)
        self.assertEqual(fit['numSlopes'], 2)
        np.testing.assert_allclose(fit['T'], [0.4, 2.0], rtol=1e-3)
        np.testing.assert_allclose(fit['A'], [1.0, 10 ** -2.5], rtol=1e-3)
        np.testing.assert_allclose(fit['noise'], 1e-6, rtol=1e-2)

    def test_impulse_responses_with_one_and_with_two_decays(self):
        # Decaying white noise over a noise floor. One decay of 0.7 s is
        # not split in two, and a decay of 0.4 s with one of 2 s, 20 dB
        # lower, gives both times, which no straight line would.
        fs = 16000
        t = np.arange(4 * fs) / fs
        for seed, T in ((0, [0.7]), (0, [0.4, 2.0])):
            rng = np.random.default_rng(seed)
            ir = rng.standard_normal(t.size) * 10 ** (-3 * t / T[0]) \
                + 1e-4 * rng.standard_normal(t.size)
            if len(T) == 2:
                ir = ir + 0.1 * rng.standard_normal(t.size) \
                    * 10 ** (-3 * t / T[1])
            time, curve = decay.schroeder_curve(ir, fs)
            fit = decay.multislope(time, curve[:, 0])
            print('\n  T =', np.round(fit['T'], 3), ' rms =',
                  round(fit['rms'], 3), 'dB  bic =',
                  [round(c['bic']) for c in fit['candidates']])
            self.assertEqual(fit['numSlopes'], len(T))
            np.testing.assert_allclose(fit['T'], T, rtol=0.05)


if __name__ == '__main__':
    unittest.main()
