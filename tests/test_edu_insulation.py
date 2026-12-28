"""
Tests for pytta.edu.insulation, the model of Sharp for single and double
walls and the rating of ISO 717-1. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import insulation

RHO_C = 1.206 * 343.


class TestInsulation(unittest.TestCase):

    def test_mass_law_gains_6_dB_for_each_doubling(self):
        # 10 kg/m2 at 1 kHz: pi f m / (rho c) = 75.9, so
        # 10 lg(1 + 75.9^2) - 5.5 = 32.1 dB, and 6 dB more with twice the
        # mass or twice the frequency.
        TL = insulation.mass_law(1000., 10.)
        self.assertAlmostEqual(
            TL, 10 * np.log10(1 + (np.pi * 1e4 / RHO_C) ** 2) - 5.5)
        self.assertAlmostEqual(TL, 32.1, delta=0.05)
        self.assertAlmostEqual(insulation.mass_law(1000., 20.) - TL, 6.02,
                               delta=0.01)
        self.assertAlmostEqual(insulation.mass_law(2000., 10.) - TL, 6.02,
                               delta=0.01)

    def test_critical_frequency_of_a_glass_pane(self):
        # 6 mm of glass, with 2500 kg/m3, 70 GPa and nu = 0.22:
        # c^2 / (2 pi h) (12 rho (1 - nu^2) / E)^(1/2) = 1993 Hz. Twice the
        # thickness halves it.
        fc = insulation.critical_frequency(0.006, 2500., 70e9, 0.22)
        self.assertAlmostEqual(fc, 1993., delta=1.)
        self.assertAlmostEqual(
            insulation.critical_frequency(0.012, 2500., 70e9, 0.22), fc / 2)

    def test_single_panel_dips_at_the_critical_frequency(self):
        # Mass law up to fc / 2. At fc the level is the mass term plus
        # 10 lg(2 eta / pi) = -22 dB for eta = 0.01, and from there it
        # rises 9 dB per octave.
        f = np.array([500., 1000., 2000., 4000.])
        TL = insulation.single_panel(f, 15., 2000., 0.01)
        np.testing.assert_allclose(TL[:2], insulation.mass_law(f[:2], 15.))
        mass = 10 * np.log10(1 + (np.pi * 2000. * 15. / RHO_C) ** 2)
        self.assertAlmostEqual(TL[2], mass + 10 * np.log10(0.02 / np.pi))
        self.assertAlmostEqual(TL[3] - TL[2], 9.03, delta=0.01)

    def test_double_wall_by_its_three_ranges(self):
        # Two leaves of 10 kg/m2 with 100 mm between them:
        # f0 = (1.8 x 1.206 x 343^2 x 20 / (0.1 x 100))^(1/2) / (2 pi) =
        # 113.7 Hz, and the limiting frequency is 546 Hz. Below f0 it is one panel of
        # 20 kg/m2, between them the two leaves plus 20 lg(2 k d), and
        # above the two leaves plus 6 dB.
        f0 = insulation.mass_air_mass(10., 10., 0.1)
        self.assertAlmostEqual(f0, 113.7, delta=0.1)
        f = np.array([50., 250., 1000.])
        TL = insulation.double_panel(f, 10., 10., 0.1, 3000., 3000.)
        leaf = insulation.mass_law(f, 10.)
        self.assertAlmostEqual(TL[0], insulation.mass_law(50., 20.))
        self.assertAlmostEqual(
            TL[1], 2 * leaf[1] + 20 * np.log10(2 * 2 * np.pi * 250. / 343.
                                               * 0.1))
        self.assertAlmostEqual(TL[2], 2 * leaf[2] + 6)

    def test_weighted_index_by_shifting_the_reference_curve(self):
        # A curve parallel to the reference, with 45 at 500 Hz, has
        # Rw = 47: the reference can go 2 dB above it in the 16 bands,
        # which adds to the 32 dB allowed. Taking 2 dB off every band
        # gives 45, and 2.1 dB off is one too many.
        reference = np.array([33, 36, 39, 42, 45, 48, 51, 52, 53, 54, 55,
                              56, 56, 56, 56, 56], dtype=float)
        curve = reference - 7
        self.assertEqual(insulation.weighted_index(curve)[0], 47)
        Rw, deviations = insulation.weighted_index(curve - 2.0)
        self.assertEqual(Rw, 45)
        self.assertAlmostEqual(np.sum(deviations), 32.0)
        self.assertEqual(insulation.weighted_index(curve - 2.1)[0], 44)
        with self.assertRaises(ValueError):
            insulation.weighted_index(curve[:10])

    def test_designer_shows_the_gain_of_a_double_wall(self):
        # The same 40 kg/m2 as one leaf or as two with a gap of 75 mm.
        demo = insulation.WallDesigner(show=False, m1=40., fc1=1500.)
        single = demo.Rw
        demo.set(wall='double', m1=20., m2=20., fc1=3000., fc2=3000.)
        self.assertGreater(demo.Rw, single + 8)
        self.assertIn('mass-air-mass', demo.axes.get_title())
        demo.close()


if __name__ == '__main__':
    unittest.main()
