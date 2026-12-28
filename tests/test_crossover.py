"""
Tests for pytta.crossover. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import crossover

FS = 96000
F = np.geomspace(50., 15000., 400)


def level(response):
    return 20 * np.log10(np.abs(response))


def at_crossover(kind, **options):
    low, high = crossover.design(kind, 2000., FS)
    return crossover.responses(low, high, [2000.], FS, **options)


class TestCrossover(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_linkwitz_riley_is_6_dB_down_and_sums_flat(self):
        for kind, invert in (('Linkwitz-Riley 2', True),
                             ('Linkwitz-Riley 4', False),
                             ('Linkwitz-Riley 8', False)):
            point = at_crossover(kind, invert=invert)
            self.assertAlmostEqual(level(point['low'])[0], -6.02, delta=0.02)
            self.assertAlmostEqual(level(point['high'])[0], -6.02,
                                   delta=0.02)
            low, high = crossover.design(kind, 2000., FS)
            total = crossover.responses(low, high, F, FS, invert=invert)
            np.testing.assert_allclose(level(total['sum']), 0., atol=0.01)

    def test_butterworth_is_3_dB_down_and_odd_orders_sum_flat(self):
        for kind in ('Butterworth 1', 'Butterworth 3'):
            point = at_crossover(kind)
            self.assertAlmostEqual(level(point['low'])[0], -3.01, delta=0.02)
            # A quarter of a turn apart.
            self.assertAlmostEqual(
                abs(np.degrees(np.angle(point['high'] / point['low']))[0]),
                90., delta=0.5)
            low, high = crossover.design(kind, 2000., FS)
            np.testing.assert_allclose(
                level(crossover.responses(low, high, F, FS)['sum']), 0.,
                atol=0.01)

    def test_second_order_needs_one_driver_inverted(self):
        # In phase the two cancel at the crossover; with the tweeter
        # inverted the Butterworth has a bump of 3 dB there.
        self.assertLess(level(at_crossover('Butterworth 2')['sum'])[0], -40.)
        self.assertAlmostEqual(
            level(at_crossover('Butterworth 2', invert=True)['sum'])[0],
            3.01, delta=0.02)
        self.assertLess(level(at_crossover('Linkwitz-Riley 2')['sum'])[0],
                        -40.)

    def test_tweeter_out_of_line_digs_a_dip(self):
        # Half a wavelength at 2 kHz is 86 mm: the sum cancels there.
        delay = crossover.alignment_delay(0.08575)
        self.assertAlmostEqual(delay, 0.25e-3)
        self.assertLess(
            level(at_crossover('Linkwitz-Riley 4', delay=delay)['sum'])[0],
            -40.)

    def test_split_signals_add_to_the_sum_response(self):
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(8192)
        low, high = crossover.design('Linkwitz-Riley 4', 2000., FS)
        woofer, tweeter = crossover.split(noise, low, high)
        self.assertAlmostEqual(np.sum((woofer + tweeter)**2)
                               / np.sum(noise**2), 1., delta=0.02)
        with self.assertRaises(ValueError):
            crossover.design('Bessel 4', 2000., FS)

    def test_panel_shows_the_ripple_of_the_sum(self):
        panel = crossover.CrossoverPanel(show=False)
        self.assertLess(panel.ripple, 0.01)
        panel.set(offset=40.)
        self.assertGreater(panel.ripple, 3.)
        panel.set(offset=0., kind='Butterworth 2', polarity='inverted')
        self.assertAlmostEqual(panel.ripple, 3.01, delta=0.02)


if __name__ == '__main__':
    unittest.main()
