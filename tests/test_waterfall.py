"""
Tests for pytta.waterfall with a resonance of known frequency and time
constant, h(t) = exp(-t / tau) sin(2 pi f0 t). Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import waterfall

FS = 48000
F0, TAU = 2000., 0.002


def resonance():
    t = np.arange(int(0.05 * FS)) / FS
    return np.exp(-t / TAU) * np.sin(2 * np.pi * F0 * t)


class TestWaterfall(unittest.TestCase):

    def test_csd_falls_at_the_rate_of_the_resonance(self):
        # After t the resonance is exp(-t / tau) times itself, so its
        # line falls 8.686 / tau dB per second: 4.34 dB per millisecond.
        freq, times, level = waterfall.cumulative_spectral_decay(
            resonance(), FS, timeSpan=0.004, numSlices=9)
        line = level[np.argmin(np.abs(freq - F0))]
        slope = np.polyfit(times, line, 1)[0]
        self.assertAlmostEqual(slope, -8.686 / TAU, delta=0.03 * 8.686 / TAU)
        self.assertEqual(level.shape, (freq.size, 9))
        self.assertAlmostEqual(np.max(level[:, 0]), 0.)

    def test_burst_decay_falls_by_period(self):
        # The same resonance loses 8.686 / (tau f0) = 2.17 dB per period.
        freq, periods, level = waterfall.burst_decay(
            resonance(), FS, frequencies=[F0], numPeriods=20)
        late = periods >= 6
        slope = np.polyfit(periods[late], level[0, late], 1)[0]
        self.assertAlmostEqual(slope, -8.686 / (TAU * F0), delta=0.05)

    def test_burst_decay_finds_the_resonance_in_frequency(self):
        # Ten periods after the start the band of the resonance is the
        # strongest one.
        freq, periods, level = waterfall.burst_decay(
            resonance(), FS, frequencies=[500., 1000., 2000., 4000., 8000.],
            numPeriods=12)
        self.assertEqual(freq[np.argmax(level[:, periods == 10.][:, 0])],
                         F0)

    def test_plot_runs_for_both_displays(self):
        import matplotlib.pyplot as plt
        ax = waterfall.plot_decay(*waterfall.cumulative_spectral_decay(
            resonance(), FS, numSlices=5))
        self.assertEqual(ax.get_ylabel(), 'Time [ms]')
        ax = waterfall.plot_decay(*waterfall.burst_decay(
            resonance(), FS, frequencies=[1000., 2000., 4000.],
            numPeriods=5))
        self.assertEqual(ax.get_ylabel(), 'Periods')
        plt.close('all')


if __name__ == '__main__':
    unittest.main()
