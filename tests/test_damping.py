"""
Tests for pytta.damping with the response of one mode with hysteretic
damping, alpha = A / (w_r^2 - w^2 + j eta w_r^2), of known natural
frequency, loss factor and modal constant. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import damping

F0, ETA = 100., 0.02
FREQ = np.arange(90., 110., 0.02)


def receptance(modal=1., residual=0.):
    w2, wr2 = (2 * np.pi * FREQ) ** 2, (2 * np.pi * F0) ** 2
    return modal / (wr2 - w2 + 1j * ETA * wr2) + residual


class TestDamping(unittest.TestCase):

    def test_half_power_bandwidth_gives_the_loss_factor(self):
        # (f2 - f1) / f0 at 3 dB, and the same eta from the width at 6 dB
        # with the factor (10^(n/10) - 1)^(1/2).
        for drop in (3.0103, 6.):
            f0, eta = damping.half_power(FREQ, np.abs(receptance()), drop)
            self.assertAlmostEqual(f0, F0, delta=0.02)
            self.assertAlmostEqual(eta, ETA, delta=0.01 * ETA)

    def test_loss_factor_and_decay_time(self):
        # eta = ln(10^6) / (2 pi f T60): 1.1 s at 100 Hz is 0.01999, the
        # 2.2 / (f T60) of the handbooks, and back.
        self.assertAlmostEqual(damping.loss_factor_from_decay(100., 1.1),
                               0.019989, places=6)
        self.assertAlmostEqual(damping.decay_time(100., 0.02), 1.0993,
                               places=3)

    def test_circle_fit_of_one_mode(self):
        result = damping.circle_fit(FREQ, receptance())
        self.assertAlmostEqual(result['f0'], F0, delta=1e-3)
        self.assertAlmostEqual(result['eta'], ETA, delta=1e-4 * ETA)
        self.assertAlmostEqual(result['modalConstant'], 1., delta=1e-3)
        self.assertLess(result['residual'], 1e-6)

    def test_circle_fit_is_not_biased_by_the_other_modes(self):
        # A complex modal constant and a constant added by the other
        # modes, as large as a third of the peak. The circle fit gives the
        # same frequency and loss factor, and the half-power bandwidth is
        # off by more than 10 %.
        modal = 2. * np.exp(0.5j)
        peak = 2. / (ETA * (2 * np.pi * F0) ** 2)
        response = receptance(modal, residual=peak * (0.25 + 0.2j))
        result = damping.circle_fit(FREQ, response)
        self.assertAlmostEqual(result['f0'], F0, delta=1e-3)
        self.assertAlmostEqual(result['eta'], ETA, delta=1e-3 * ETA)
        self.assertAlmostEqual(result['modalConstant'], modal, delta=2e-3)
        _, biased = damping.half_power(FREQ, np.abs(response))
        print(f'\n  half-power with the other modes: eta = {biased:.4f}')
        self.assertGreater(abs(biased - ETA), 0.1 * ETA)


if __name__ == '__main__':
    unittest.main()
