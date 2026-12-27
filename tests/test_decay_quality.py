"""
Tests for the indicators of the quality of a decay curve in
pytta.RoomAnalysis: the non-linearity and the curvature of ISO 3382-2:2008,
Annex B, and the level above the background noise of ISO 3382-1:2009, 5.3.3.

The impulse responses are synthetic decays of white noise, so the decay
time, the second slope and the noise level are known. Each test pins one
rule.
"""
import os
import unittest
import warnings

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

import pytta
from pytta.classes.analysis import decay_nonlinearity

FS = 48000


def synthetic_ir(noise_dB, T2=None, seed=0):
    # Decay with T = 1 s over a steady noise `noise_dB` below its start.
    # With T2, a second decay 30 dB lower and T2 long bends the curve
    # about 23 dB below its start, inside the range of T30.
    rng = np.random.default_rng(seed)
    t = np.arange(int(3.0 * FS)) / FS
    h = rng.standard_normal(t.size) * 10 ** (-3 * t / 1.0)
    if T2 is not None:
        h = rng.standard_normal(t.size) * 10 ** (-3 * t / 0.4) \
            + 10 ** (-30 / 20) * rng.standard_normal(t.size) \
            * 10 ** (-3 * t / T2)
    h = h + 10 ** (noise_dB / 20) * rng.standard_normal(t.size)
    return pytta.SignalObj(h, 'time', FS, signalType='energy')


def analyse(ir):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pytta.RoomAnalysis(ir, nthOct=1, minFreq=500., maxFreq=2000.)


class TestDecayQuality(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.clean = analyse(synthetic_ir(-70))
        cls.bent = analyse(synthetic_ir(-70, T2=2.0))
        cls.noisy = analyse(synthetic_ir(-38))
        for name in ('clean', 'bent', 'noisy'):
            room = getattr(cls, name)
            print(f'\n  {name:6s} xi = {np.round(room.nonlinearity(), 2)}'
                  f'  C = {np.round(room.curvature, 1)}'
                  f'  PSNR = {np.round(room.PSNR, 1)}')

    def test_nonlinearity_is_the_permillage_of_one_minus_r_squared(self):
        # Equation (B.3) against the correlation coefficient of numpy, on
        # an analytic curve with two slopes; a straight curve gives zero.
        t = np.arange(0, 3, 1e-4)
        straight = 10 ** (-6 * t)
        double = 10 ** (-6 * t / 0.4) + 10 ** (-1.5) * 10 ** (-6 * t / 2.0)
        level = 10 * np.log10(double / double[0])
        inside = (level <= -5) & (level > -35)
        r = np.corrcoef(t[inside], level[inside])[0, 1]
        xi = decay_nonlinearity(30, [(straight, t), (double / double[0], t)])
        self.assertAlmostEqual(xi[0], 0.0, places=6)
        self.assertAlmostEqual(xi[1], 1000 * (1 - r ** 2), delta=0.5)
        self.assertGreater(xi[1], 10)

    def test_curvature_is_the_percentage_of_T30_over_T20(self):
        # Equation (B.4): within the spread of one response for one slope,
        # and above the 10 % that the standard calls suspicious for two.
        for room in (self.clean, self.bent):
            np.testing.assert_allclose(
                room.curvature, 100 * (room.T30 / room.T20 - 1), atol=1e-4)
        self.assertTrue(np.all(np.abs(self.clean.curvature) < 10))
        self.assertTrue(np.all(self.bent.curvature > 10))

    def test_a_straight_decay_with_enough_range_passes(self):
        check = self.clean.decay_check('T30')
        for key in ('range', 'nonlinearity', 'curvature', 'valid'):
            self.assertTrue(np.all(check[key]), key)

    def test_two_slopes_fail_for_the_shape_and_not_for_the_range(self):
        check = self.bent.decay_check('T30')
        self.assertTrue(np.all(check['range']))
        self.assertFalse(np.any(check['curvature']))
        self.assertFalse(np.any(check['valid']))

    def test_noise_38_dB_down_allows_T20_and_not_T30(self):
        # 5.3.3 of ISO 3382-1: 35 dB above the noise for T20, 45 dB for T30.
        self.assertTrue(np.all(self.noisy.decay_check('T20')['range']))
        self.assertFalse(np.any(self.noisy.decay_check('T30')['range']))


if __name__ == '__main__':
    unittest.main()
