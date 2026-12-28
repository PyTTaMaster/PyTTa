"""
Tests for pytta.adaptive. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

from pytta import adaptive

SYSTEM = np.array([0.5, -0.3, 0.2, 0.1, -0.05])


def level(signal):
    return 10 * np.log10(np.mean(np.asarray(signal)**2))


class TestAdaptive(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_each_algorithm_identifies_a_known_system(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(4000)
        d = ss.lfilter(SYSTEM, 1., x)
        for result in (adaptive.lms(x, d, 8, 0.02),
                       adaptive.nlms(x, d, 8, 0.5),
                       adaptive.rls(x, d, 8)):
            np.testing.assert_allclose(result['weights'][:5], SYSTEM,
                                       atol=1e-3)
            np.testing.assert_allclose(result['weights'][5:], 0., atol=1e-3)
            self.assertLess(level(result['error'][-500:]), -60.)

    def test_lms_depends_on_the_level_and_nlms_does_not(self):
        # The same step with the input 10 times larger: LMS is past its
        # bound, 2 / (8 x 100), and blows up; NLMS does the same as
        # before.
        rng = np.random.default_rng(0)
        x = 10 * rng.standard_normal(2000)
        d = ss.lfilter(SYSTEM, 1., x)
        self.assertFalse(np.all(np.isfinite(
            adaptive.lms(x, d, 8, 0.02)['weights'])))
        np.testing.assert_allclose(adaptive.nlms(x, d, 8, 0.5)['weights'][:5],
                                   SYSTEM, atol=1e-3)

    def test_rls_does_not_slow_down_with_a_coloured_input(self):
        rng = np.random.default_rng(1)
        x = ss.lfilter([1.], [1., -0.95], rng.standard_normal(1500))
        d = ss.lfilter(SYSTEM, 1., x)
        early = slice(200, 400)
        slow = level(adaptive.nlms(x, d, 8, 0.5)['error'][early])
        fast = level(adaptive.rls(x, d, 8)['error'][early])
        self.assertLess(fast, slow - 40.)

    def test_filtered_x_lms_cancels_a_tone(self):
        # A 200 Hz tone at 8 kHz, a secondary path with 6 samples of
        # delay. With the right estimate of the path the tone falls more
        # than 40 dB; with the estimate turned by 180 degrees the
        # algorithm walks the wrong way.
        n = np.arange(8000)
        reference = np.sin(2 * np.pi * 200 * n / 8000)
        disturbance = 0.8 * np.sin(2 * np.pi * 200 * n / 8000 + 1.)
        path = np.zeros(8)
        path[6] = 0.7
        good = adaptive.fxlms(reference, disturbance, path, 16, 0.01)
        self.assertGreater(good['reduction'], 40.)
        bad = adaptive.fxlms(reference, disturbance, path, 16, 0.01,
                             secondaryEstimate=-path)
        self.assertFalse(bad['reduction'] > 0.)

    def test_panel_learns_the_system_down_to_the_noise(self):
        panel = adaptive.AdaptivePanel(show=False)
        np.testing.assert_allclose(panel.result['weights'][:24],
                                   panel.system(), atol=0.02)
        self.assertAlmostEqual(panel.finalError, -40., delta=3.)
        panel.set(noise=-60., algorithm='RLS', input='coloured')
        self.assertAlmostEqual(panel.finalError, -60., delta=3.)
        # Too few coefficients for the system: the error stays high.
        panel.set(taps=8.)
        self.assertGreater(panel.finalError, -30.)


if __name__ == '__main__':
    unittest.main()
