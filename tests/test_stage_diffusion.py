"""
Tests for pytta.stage (ISO 3382-1, Annex C) and pytta.diffusion. Each
test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import diffusion, stage

FS = 8000


class TestStage(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_support_of_a_response_of_three_impulses(self):
        # Direct sound of 1, a reflection of 0.1 at 50 ms and one of
        # 0.05 at 300 ms: -20 dB of early and -26.02 dB of late support.
        ir = np.zeros(2 * FS)
        ir[0], ir[int(0.05 * FS)], ir[int(0.3 * FS)] = 1., 0.1, 0.05
        result = stage.support(ir, FS)
        self.assertAlmostEqual(result['early'], -20., places=6)
        self.assertAlmostEqual(result['late'], -26.0206, places=4)
        self.assertAlmostEqual(result['total'],
                               10 * np.log10(0.01 + 0.0025), places=6)

    def test_windows_start_at_the_direct_sound(self):
        # The same response 30 ms later gives the same; a reflection at
        # 15 ms is in neither window; the floor reflection at 5 ms adds
        # to the direct sound.
        ir = np.zeros(2 * FS)
        shift = int(0.03 * FS)
        ir[shift], ir[shift + int(0.05 * FS)] = 1., 0.1
        self.assertAlmostEqual(stage.support(ir, FS)['early'], -20.,
                               places=6)
        ir[shift + int(0.015 * FS)] = 0.5
        self.assertAlmostEqual(stage.support(ir, FS)['early'], -20.,
                               places=6)
        ir[shift + int(0.005 * FS)] = 1.
        self.assertAlmostEqual(stage.support(ir, FS)['early'], -23.0103,
                               places=4)

    def test_panel_follows_the_shell_and_the_hall(self):
        panel = stage.StagePanel(show=False)
        early, late = panel.result['early'], panel.result['late']
        panel.set(reflection=1.)
        self.assertGreater(panel.result['early'], early + 2.)
        # A shell at 3 m sends its reflection back 15 ms after the
        # direct sound, before the early window opens at 20 ms.
        panel.set(distance=3.)
        self.assertLess(panel.result['early'], early - 3.)
        panel.set(distance=5.)
        panel.set(level=-14.)
        self.assertAlmostEqual(panel.result['late'], late + 10., delta=0.5)


class TestDiffusion(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_limits_of_the_diffusion_coefficient(self):
        # The same level at every receiver: 1. All at one receiver: 0.
        # Two receivers of 37 with the energy: 1 / 36.
        self.assertAlmostEqual(float(diffusion.diffusion_coefficient(
            np.full(37, -12.))), 1.)
        one = np.full(37, -300.)
        one[18] = 0.
        self.assertAlmostEqual(float(diffusion.diffusion_coefficient(one)),
                               0., places=9)
        one[5] = 0.
        self.assertAlmostEqual(float(diffusion.diffusion_coefficient(one)),
                               1 / 36.)
        self.assertAlmostEqual(float(diffusion.normalized_coefficient(
            0.6, 0.2)), 0.5)

    def test_depths_of_a_quadratic_residue_diffuser(self):
        # N = 7 at 500 Hz: the sequence 0 1 4 2 2 4 1 times
        # 0.686 / 14 = 49 mm.
        depths = diffusion.quadratic_residue(7, 500.)
        np.testing.assert_allclose(
            depths, np.array([0, 1, 4, 2, 2, 4, 1]) * 0.686 / 14)

    def test_flat_panel_reflects_to_the_mirror_direction(self):
        angles, levels = diffusion.polar_response(np.zeros(20), 0.05, 2000.)
        self.assertEqual(angles[np.argmax(levels[0])], 0.)
        angles, levels = diffusion.polar_response(np.zeros(20), 0.05, 2000.,
                                                  incidence=30.)
        self.assertEqual(angles[np.argmax(levels[0])], -30.)

    def test_diffuser_spreads_where_a_flat_panel_does_not(self):
        depths = np.tile(diffusion.quadratic_residue(7, 500.), 3)
        frequency = np.array([1000., 1500., 2000., 3500.])
        _, diffuser = diffusion.polar_response(depths, 0.06, frequency)
        _, flat = diffusion.polar_response(np.zeros(21), 0.06, frequency)
        d = diffusion.diffusion_coefficient(diffuser)
        dFlat = diffusion.diffusion_coefficient(flat)
        self.assertTrue(np.all(d[:3] > 2 * dFlat[:3]))
        # At 7 times the design frequency every depth is a whole number
        # of half wavelengths: the diffuser is a flat panel again.
        np.testing.assert_allclose(diffuser[3], flat[3], atol=1e-6)

    def test_panel_compares_with_the_flat_reference(self):
        panel = diffusion.DiffuserPanel(show=False)
        above = panel.frequency > 700.
        self.assertGreater(np.mean(panel.dNormalized[above]), 0.15)
        self.assertLess(np.max(panel.dNormalized), 1.0001)
        panel.set(prime='11', periods=1.)
        self.assertEqual(panel.d.size, 60)


if __name__ == '__main__':
    unittest.main()
