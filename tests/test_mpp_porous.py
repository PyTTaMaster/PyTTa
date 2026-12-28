"""
Tests for pytta.mpp (model of Maa) and pytta.porousfit (model of Delany
and Bazley). Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import mpp, porousfit

F = np.geomspace(100., 5000., 300)


class TestMPP(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_impedance_of_the_panel(self):
        # At low frequencies the resistance is that of steady viscous
        # flow in the holes, 32 eta t / (sigma rho0 c0 d^2), and the
        # reactance that of the air in them with 4/3 of its mass plus
        # the end correction.
        d, t, sigma = 0.4e-3, 0.5e-3, 0.01
        z, k = mpp.impedance([1.], d, t, sigma)
        self.assertAlmostEqual(z[0].real, 32 * 1.81e-5 * t
                               / (sigma * 1.21 * 343. * d**2), delta=0.003)
        self.assertAlmostEqual(
            z[0].imag, 2 * np.pi * t / (sigma * 343.)
            * (4 / 3 + 0.85 * d / t), delta=1e-6)
        # Halving the hole diameter with the same open area quadruples
        # the resistance.
        small, _ = mpp.impedance([1.], d / 2, t, sigma)
        self.assertAlmostEqual(small[0].real / z[0].real, 4., delta=0.02)
        # k = d (w rho0 / (4 eta))^(1/2): 4.10 at 1 kHz for 0.4 mm,
        # close to the rule of Maa, d in millimetres times (f / 10)^(1/2).
        k = mpp.impedance([1000.], d, t, sigma)[1][0]
        self.assertAlmostEqual(k, 4.10, delta=0.01)
        self.assertAlmostEqual(k, 0.4 * np.sqrt(1000. / 10.), delta=0.15)

    def test_absorption_peaks_near_the_zero_of_the_reactance(self):
        alpha, z = mpp.absorption(F, 0.4e-3, 0.5e-3, 0.01, 0.05)
        peak = np.argmax(alpha)
        # The resistance grows with frequency, so the highest absorption
        # is a little off the zero of the reactance.
        self.assertLess(abs(z.imag[peak]), 0.2)
        r = z.real[peak]
        self.assertAlmostEqual(alpha[peak], 4 * r / (1 + r)**2, delta=0.01)
        self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
        # A broad absorber: more than an octave and a half above 0.5.
        half = F[alpha >= 0.5]
        self.assertGreater(np.log2(half[-1] / half[0]), 1.5)

    def test_panel_follows_cavity_and_holes(self):
        panel = mpp.MPPPanel(show=False)
        first, width = panel.resonance, panel.octaves
        panel.set(cavity=100.)
        self.assertLess(panel.resonance, 0.8 * first)
        # Ordinary holes of 1.5 mm have too little resistance: a
        # narrow, weak absorber.
        panel.set(cavity=50., diameter=1.5)
        self.assertLess(panel.octaves, 0.6 * width)


class TestPorousFit(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_delany_bazley_at_x_equal_to_one(self):
        # X = rho0 f / sigma = 1: z_c = rho0 c0 (1.0571 - 0.087 j) and
        # k = (w / c0)(1.0978 - 0.189 j).
        zc, k, valid = porousfit.delany_bazley([10000.], 12100.)
        self.assertAlmostEqual(zc[0] / (1.21 * 343.), 1.0571 - 0.087j)
        self.assertAlmostEqual(k[0] / (2 * np.pi * 10000. / 343.),
                               1.0978 - 0.189j)
        # 100 Hz with 20 kPa s/m2 is X = 0.006, below the range.
        self.assertFalse(porousfit.delany_bazley([100.], 20000.)[2][0])
        self.assertTrue(porousfit.delany_bazley([1000.], 20000.)[2][0])

    def test_thicker_layer_absorbs_lower(self):
        thin = porousfit.layer_absorption([250.], 10000., 0.025)[0]
        thick = porousfit.layer_absorption([250.], 10000., 0.100)[0]
        gap = porousfit.layer_absorption([250.], 10000., 0.025, 0.075)[0]
        self.assertGreater(thick, 2 * thin)
        # An air gap behind a thin layer does much of the same.
        self.assertGreater(gap, 2 * thin)
        alpha = porousfit.layer_absorption(F, 10000., 0.05)
        self.assertTrue(np.all((alpha > 0) & (alpha < 1)))

    def test_fit_recovers_the_flow_resistivity(self):
        for sigma in (5000., 20000., 60000.):
            alpha = porousfit.layer_absorption(F, sigma, 0.05)
            result = porousfit.fit_flow_resistivity(F, alpha, 0.05)
            self.assertAlmostEqual(result['flowResistivity'], sigma,
                                   delta=0.01 * sigma)
            self.assertLess(result['residual'], 1e-3)
        # With an error of 0.02 in each value, within 10 %.
        rng = np.random.default_rng(0)
        alpha = porousfit.layer_absorption(F, 20000., 0.05) \
            + 0.02 * rng.standard_normal(F.size)
        result = porousfit.fit_flow_resistivity(F, alpha, 0.05)
        self.assertAlmostEqual(result['flowResistivity'], 20000.,
                               delta=2000.)
        self.assertAlmostEqual(result['residual'], 0.02, delta=0.005)

    def test_panel_finds_its_sample(self):
        panel = porousfit.PorousFitPanel(show=False)
        self.assertAlmostEqual(panel.result['flowResistivity'], 15000.,
                               delta=2500.)
        panel.set(error=0.)
        self.assertAlmostEqual(panel.result['flowResistivity'], 15000.,
                               delta=150.)


if __name__ == '__main__':
    unittest.main()
