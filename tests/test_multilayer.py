"""
Tests for pytta.multilayer, against the mass law, the mass-air-mass
resonance and the coincidence. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import multilayer as ml

RHO_C = 1.21 * 343.


class TestMultilayer(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_single_leaf_follows_the_mass_law(self):
        # Normal incidence: 1 / (1 + (w m / (2 rho c))^2). At an angle
        # the leaf looks lighter by cos(theta).
        f = np.array([250., 1000.])
        tau = ml.transmission([ml.plate(10.)], f)
        np.testing.assert_allclose(
            tau, 1 / (1 + (2 * np.pi * f * 10. / (2 * RHO_C))**2))
        tau = ml.transmission([ml.plate(10.)], f, 60.)
        np.testing.assert_allclose(
            tau, 1 / (1 + (2 * np.pi * f * 10. * 0.5 / (2 * RHO_C))**2))
        # Field incidence: about 5 dB below normal incidence, and 6 dB
        # for twice the mass or twice the frequency.
        normal = -10 * np.log10(ml.transmission([ml.plate(10.)], [1000.]))[0]
        field = ml.reduction_index([ml.plate(10.)], [1000.])[0]
        self.assertAlmostEqual(normal - field, 5., delta=0.7)
        self.assertAlmostEqual(
            ml.reduction_index([ml.plate(20.)], [1000.])[0] - field, 6.,
            delta=0.1)

    def test_no_layer_and_a_thin_gap_change_nothing(self):
        self.assertAlmostEqual(ml.transmission([], [500.])[0], 1.)
        np.testing.assert_allclose(
            ml.transmission([ml.air(0.3)], [100., 1000.], 40.), 1.)

    def test_double_leaf_has_the_mass_air_mass_resonance(self):
        # Two leaves of 10 kg/m2 with 50 mm of air: at normal incidence
        # (1 / 2 pi)(rho c^2 (m1 + m2) / (d m1 m2))^(1/2) = 120 Hz,
        # where the wall insulates less than one leaf alone.
        f = np.arange(40., 400., 0.5)
        wall = [ml.plate(10.), ml.air(0.05), ml.plate(10.)]
        R = -10 * np.log10(ml.transmission(wall, f))
        expected = np.sqrt(1.21 * 343.**2 * 20. / (0.05 * 100.)) / (2 * np.pi)
        self.assertAlmostEqual(expected, 120.1, delta=0.1)
        self.assertAlmostEqual(f[np.argmin(R)], expected, delta=2.)
        one = -10 * np.log10(ml.transmission([ml.plate(10.)],
                                             [f[np.argmin(R)]]))[0]
        self.assertLess(np.min(R), one)
        # Well above it the wall gains 18 dB per octave, not 6.
        high = -10 * np.log10(ml.transmission(wall, [500., 1000.]))
        self.assertAlmostEqual(high[1] - high[0], 18., delta=1.)

    def test_coincidence_dip_at_the_angle_of_the_bending_wave(self):
        # A leaf with fc = 2 kHz at 60 degrees is transparent where
        # (f / fc)^2 sin^4 = 1: 2000 / sin^2(60) = 2667 Hz.
        f = np.arange(1500., 4000., 1.)
        tau = ml.transmission([ml.plate(10., 2000., 0.01)], f, 60.)
        self.assertAlmostEqual(f[np.argmax(tau)], 2666.7, delta=2.)
        # There only the damping resists: Z = w m eta, and
        # tau = (2 / (2 + Z cos(theta) / (rho c)))^2 = 0.248.
        resistance = 2 * np.pi * 2666.7 * 10. * 0.01 * 0.5 / RHO_C
        self.assertAlmostEqual(np.max(tau), (2 / (2 + resistance))**2,
                               delta=0.002)
        # More damping makes the dip shallower.
        damped = ml.transmission([ml.plate(10., 2000., 0.1)], f, 60.)
        self.assertLess(np.max(damped), 0.1 * np.max(tau))

    def test_fill_damps_the_cavity_resonances(self):
        # 100 mm of cavity has its first resonance across the gap at
        # 1715 Hz, where the empty wall has a dip that the fill removes.
        f = np.array([1715.])
        leaves = ml.plate(10.)
        empty = -10 * np.log10(ml.transmission(
            [leaves, ml.air(0.1), leaves], f))[0]
        filled = -10 * np.log10(ml.transmission(
            [leaves, ml.porous(0.1, 10000.), leaves], f))[0]
        self.assertGreater(filled, empty + 15.)

    def test_panel_compares_with_one_leaf_of_the_same_mass(self):
        panel = ml.WallPanel(show=False)
        self.assertGreater(panel.Rw, panel.singleRw + 10)
        filled = panel.Rw
        panel.set(wall='double, empty')
        self.assertLess(panel.Rw, filled)
        panel.set(wall='single leaf')
        self.assertEqual(panel.Rw, panel.singleRw)
        panel.set(wall='triple, filled')
        self.assertEqual(len(panel.layers()), 5)


if __name__ == '__main__':
    unittest.main()
