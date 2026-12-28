"""
Tests for pytta.edu.mufflers, the transfer matrices of reactive
silencers. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import mufflers

AREA = np.pi * 0.025 ** 2
C0 = 343.


class TestMufflers(unittest.TestCase):

    def test_a_plain_duct_loses_nothing(self):
        TL = mufflers.transmission_loss(
            mufflers.duct([100., 500., 1700.], 0.4, AREA), AREA)
        np.testing.assert_allclose(TL, 0., atol=1e-9)

    def test_expansion_chamber_by_its_matrix_and_by_its_formula(self):
        # Area ratio 4 and 0.3 m: the highest loss, where the chamber is
        # a quarter of a wavelength (286 Hz), is
        # 10 lg(1 + 1/4 (4 - 1/4)^2) = 6.5 dB, and there is none where it
        # is half a wavelength (572 Hz).
        f = np.array([100., C0 / 1.2, C0 / 0.6])
        formula = mufflers.expansion_chamber(f, 0.3, 4.)
        matrix = mufflers.transmission_loss(
            mufflers.duct(f, 0.3, 4 * AREA), AREA)
        np.testing.assert_allclose(matrix, formula, atol=1e-9)
        self.assertAlmostEqual(formula[1], 6.55, places=2)
        self.assertAlmostEqual(formula[2], 0., places=9)

    def test_helmholtz_resonator_takes_its_frequency_out(self):
        # 500 ml with a neck of 30 mm and 10 mm of radius:
        # Ma = rho (0.03 + 0.017) / (pi 1e-4), and the loss is highest at
        # 1 / (2 pi (Ma Ca)^(1/2)).
        f = np.linspace(50., 400., 3501)
        Zb, f0 = mufflers.helmholtz_impedance(f, 500e-6, 0.03, 0.01)
        Ma = 1.21 * 0.047 / (np.pi * 1e-4)
        Ca = 500e-6 / (1.21 * C0 ** 2)
        self.assertAlmostEqual(f0, 1 / (2 * np.pi * np.sqrt(Ma * Ca)))
        with np.errstate(divide='ignore'):
            TL = mufflers.transmission_loss(mufflers.branch(Zb), AREA)
        self.assertAlmostEqual(f[np.argmax(TL)], f0, delta=0.1)
        self.assertGreater(np.max(TL), 40.)
        self.assertLess(TL[0], 2.)

    def test_quarter_wave_tube_and_its_odd_multiples(self):
        # A tube of 0.25 m has no impedance at 343 Hz and at 1029 Hz, and
        # is closed to the duct at 686 Hz, where it loses nothing.
        Zb = mufflers.quarter_wave_impedance([343., 686., 1029.], 0.25, AREA)
        self.assertAlmostEqual(abs(Zb[0]), 0., delta=1e-6)
        self.assertAlmostEqual(abs(Zb[2]), 0., delta=1e-5)
        TL = mufflers.transmission_loss(mufflers.branch(Zb[1:2]), AREA)
        self.assertAlmostEqual(TL[0], 0., delta=1e-6)

    def test_pieces_in_a_row(self):
        # Two ducts in a row are one duct with the length of both.
        f = [130., 870.]
        both = mufflers.chain(mufflers.duct(f, 0.2, AREA),
                              mufflers.duct(f, 0.3, AREA))
        np.testing.assert_allclose(both, mufflers.duct(f, 0.5, AREA),
                                   atol=1e-12)

    def test_demonstration(self):
        demo = mufflers.MufflerDemo(show=False)
        self.assertAlmostEqual(demo.tuned, C0 / 1.2)
        self.assertAlmostEqual(
            np.max(demo.curve()),
            10 * np.log10(1 + 0.25 * (9 - 1 / 9) ** 2), delta=0.01)
        demo.set('kind', 'quarter-wave tube')
        self.assertGreater(np.max(demo.curve()), 30.)
        demo.set('kind', 'Helmholtz resonator')
        self.assertIn('Helmholtz', demo.axes.get_title())
        demo.close()


if __name__ == '__main__':
    unittest.main()
