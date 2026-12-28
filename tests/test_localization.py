"""
Tests for pytta.localization. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

from pytta import localization

FS = 16000


def line(count, spacing):
    return np.column_stack([(np.arange(count) - (count - 1) / 2) * spacing,
                            np.zeros(count)])


class TestLocalization(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_gcc_phat_finds_a_fraction_of_a_sample(self):
        # A coloured noise, 2.5 samples late at the second microphone.
        rng = np.random.default_rng(0)
        noise = ss.lfilter([1.], [1., -0.95], rng.standard_normal(8192))
        pair = localization.plane_wave(
            noise, [[0., 0.], [1., 0.]], -90., FS,
            speedOfSound=FS / 2.5)
        delay, lags, correlation = localization.gcc_phat(pair[:, 0],
                                                         pair[:, 1], FS)
        self.assertAlmostEqual(delay * FS, 2.5, delta=0.07)
        self.assertEqual(lags.size, correlation.size)

    def test_direction_from_the_delay_of_a_pair(self):
        # 20 cm apart and 30 degrees: tau = 0.2 sin(30) / 343 = 0.29 ms.
        rng = np.random.default_rng(1)
        pair = localization.plane_wave(rng.standard_normal(8192),
                                       line(2, 0.2), 30., FS)
        delay, _, _ = localization.gcc_phat(pair[:, 1], pair[:, 0], FS,
                                            maxDelay=0.2 / 343.)
        self.assertAlmostEqual(delay, 0.2 * 0.5 / 343., delta=5e-6)
        self.assertAlmostEqual(
            localization.direction_of_pair(delay, 0.2), 30., delta=0.7)
        self.assertEqual(localization.direction_of_pair(1., 0.2), 90.)

    def test_beamforming_map_peaks_at_the_sources(self):
        rng = np.random.default_rng(2)
        positions = line(12, 0.05)
        signals = localization.plane_wave(rng.standard_normal(4096),
                                          positions, -40., FS) \
            + localization.plane_wave(rng.standard_normal(4096), positions,
                                      20., FS)
        angles, level, estimate = localization.delay_and_sum(
            signals, positions, FS, band=(500., 3000.))
        self.assertIn(round(estimate), (-40, 20))
        for direction in (-40., 20.):
            near = np.abs(angles - direction) < 6
            self.assertGreater(np.max(level[near]), -3.)
            self.assertAlmostEqual(angles[near][np.argmax(level[near])],
                                   direction, delta=1.5)
        self.assertLess(level[angles == -10.][0], -8.)

    def test_spacing_above_half_a_wavelength_brings_a_false_peak(self):
        # 3 to 3.4 kHz with microphones 20 cm apart, almost two
        # wavelengths: other directions line up as well as the true one.
        rng = np.random.default_rng(3)
        for spacing, aliased in ((0.04, False), (0.20, True)):
            positions = line(8, spacing)
            signals = localization.plane_wave(rng.standard_normal(4096),
                                              positions, 10., FS)
            angles, level, _ = localization.delay_and_sum(
                signals, positions, FS, band=(3000., 3400.))
            away = np.abs(angles - 10.) > 20
            self.assertEqual(bool(np.max(level[away]) > -3.), aliased)

    def test_panel_finds_its_source(self):
        panel = localization.ArrayPanel(show=False)
        self.assertAlmostEqual(panel.estimate, 25., delta=1.)
        panel.set(angle=-50., microphones=12.)
        self.assertAlmostEqual(panel.estimate, -50., delta=1.5)
        self.assertAlmostEqual(panel.aliasing, 343. / 0.12)


if __name__ == '__main__':
    unittest.main()
