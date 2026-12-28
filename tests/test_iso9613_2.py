"""
Tests for pytta.iso9613_2 with the equations and tables of ISO 9613-2:1996.
The expected numbers were worked out from the equations of the standard,
apart from the module. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import iso9613_2 as iso


class TestISO9613Part2(unittest.TestCase):

    def test_divergence_and_atmospheric_absorption(self):
        # Equation (7): 11 dB at 1 m and 51 dB at 100 m. Equation (8) with
        # Table 2 at 10 degrees and 70 %: 3,7 dB/km at 1 kHz, 1,85 dB in
        # 500 m.
        np.testing.assert_allclose(iso.divergence([1., 100.]), [11., 51.])
        Aatm = iso.atmospheric(iso.table_alpha(10, 70), 500.)
        self.assertAlmostEqual(Aatm[4], 1.85, places=12)
        with self.assertRaises(ValueError):
            iso.table_alpha(25, 60)

    def test_ground_effect_of_hard_and_of_porous_ground(self):
        # Table 3 with dp = 200 m and hs = hr = 1,5 m, so that
        # q = 1 - 90 / 200 = 0,55. Hard ground: -1,5 - 1,5 - 3 q = -4,65 dB
        # in every band. Porous ground: the same at 63 Hz, the functions
        # a' to d' from 125 Hz to 1 kHz, and zero above.
        np.testing.assert_allclose(iso.ground(200., 1.5, 1.5),
                                   np.full(8, -4.65))
        np.testing.assert_allclose(
            iso.ground(200., 1.5, 1.5, 1., 1., 1.),
            [-4.65, 2.3408, 13.7897, 9.7642, 1.2958, 0., 0., 0.], atol=1e-4)

    def test_alternative_ground_effect(self):
        # Equation (10) with d = 500 m and hm = 2 m: 4,8 - 0,008 17,6 =
        # 4,66 dB, never negative. Equation (11) with dp = 100 m and
        # hs = hr = 1 m: 10 lg(1 + 10000 / 10004) = 3,01 dB.
        self.assertAlmostEqual(iso.ground_alternative(500., 2.), 4.6592)
        self.assertEqual(iso.ground_alternative(50., 20.), 0.)
        self.assertAlmostEqual(iso.ground_directivity(100., 1., 1.), 3.0094,
                               places=4)

    def test_barrier_with_single_diffraction(self):
        # Source and receiver 10 m to each side of a barrier whose edge is
        # 3 m above the line between them: dss = dsr = 109^(1/2) and
        # z = 0,8806 m. K_met = 0,98256, and Equation (14) gives 7,93 dB at
        # 63 Hz and 17,32 dB at 1 kHz. At 8 kHz it gives 26,1 dB, which is
        # limited to 20 dB. Equation (12) then takes the ground effect off.
        dss = np.sqrt(109.)
        z = iso.path_difference(dss, dss, 20.)
        self.assertAlmostEqual(z, 0.8806, places=4)
        Dz = iso.barrier(z, dss, dss, 20.)
        np.testing.assert_allclose(Dz[[0, 4, 7]], [7.9285, 17.3157, 20.],
                                   atol=1e-4)
        Abar = iso.barrier(z, dss, dss, 20., Agr=np.full(8, -3.))
        self.assertAlmostEqual(Abar[4], 20.3157, places=4)
        # Line of sight above the edge: z is negative and nothing is left
        # from the band where 3 + (C2 / lambda) z falls below 1.
        clear = iso.barrier(iso.path_difference(dss, dss, 20., blocked=False),
                            dss, dss, 20.)
        self.assertEqual(clear[7], 0.)

    def test_double_diffraction_raises_the_limit_to_25_dB(self):
        # Equation (15) at 1 kHz with e = 5 m: C3 = 2,485.
        dss = np.sqrt(109.)
        z = iso.path_difference(dss, dss, 25., e=5.)
        Dz = iso.barrier(z, dss, dss, 25., e=5.)
        Kmet = np.exp(-(1 / 2000) * np.sqrt(109. * 25. / (2 * z)))
        self.assertAlmostEqual(
            Dz[4], 10 * np.log10(3 + (20 / 0.34) * 2.485 * z * Kmet),
            places=3)
        self.assertEqual(Dz[7], 25.)

    def test_meteorological_correction_and_a_weighted_level(self):
        # Equations (21) and (22): nothing up to 10 (hs + hr), then
        # C0 (1 - 100 / 1000). Equation (5): eight bands of 60 dB sum to
        # 66,99 dB(A).
        self.assertEqual(iso.meteorological(50., 5., 5., 2.), 0.)
        self.assertAlmostEqual(iso.meteorological(1000., 5., 5., 2.), 1.8)
        self.assertAlmostEqual(iso.a_weighted_level(np.full(8, 60.)),
                               66.9871, places=4)


if __name__ == '__main__':
    unittest.main()
