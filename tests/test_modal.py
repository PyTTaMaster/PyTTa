"""
Tests for pytta.modal, on structures of known modes. Each test pins one
rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import modal

F = np.arange(5., 500., 0.1)
NATURAL = np.array([50., 180., 400.])
ZETA = np.array([0.01, 0.02, 0.005])
CONSTANTS = np.array([1., -0.6, 0.8])


class TestModal(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_receptance_of_one_mode(self):
        # Far below the resonance it is the static value A / w_r^2, and
        # at the resonance A / (2 j zeta w_r^2).
        wr = 2 * np.pi * 50.
        H = modal.frf_from_modes([0., 50.], [50.], [0.01], [1.])
        self.assertAlmostEqual(H[0], 1 / wr**2)
        self.assertAlmostEqual(H[1], 1 / (2j * 0.01 * wr**2))
        # An accelerance turned back into the receptance.
        f = np.array([10., 50.])
        H = modal.frf_from_modes(f, [50.], [0.01], [1.])
        np.testing.assert_allclose(modal.to_receptance(
            f, -(2 * np.pi * f)**2 * H, 'accelerance'), H)

    def test_peak_picking_reads_frequency_and_damping(self):
        H = modal.frf_from_modes(F, NATURAL, ZETA, CONSTANTS)
        modes = modal.peak_picking(F, H)
        self.assertEqual(len(modes), 3)
        for mode, natural, zeta, constant in zip(modes, NATURAL, ZETA,
                                                 CONSTANTS):
            self.assertAlmostEqual(mode['frequency'], natural,
                                   delta=0.002 * natural)
            self.assertAlmostEqual(mode['damping'], zeta, delta=0.1 * zeta)
            self.assertAlmostEqual(mode['constant'], abs(constant),
                                   delta=0.15 * abs(constant))

    def test_least_squares_fit_is_closer_and_stands_noise(self):
        rng = np.random.default_rng(0)
        H = modal.frf_from_modes(F, NATURAL, ZETA, CONSTANTS)
        # Noise 60 dB below the highest peak, 27 dB below the weakest.
        H = H + 1e-3 * np.max(np.abs(H)) * (rng.standard_normal(F.size)
                                            + 1j * rng.standard_normal(F.size))
        for natural, zeta, constant, band in zip(
                NATURAL, ZETA, CONSTANTS,
                ((40., 60.), (165., 195.), (380., 420.))):
            mode = modal.sdof_fit(F, H, band)
            self.assertAlmostEqual(mode['frequency'], natural,
                                   delta=0.0005 * natural)
            self.assertAlmostEqual(mode['damping'], zeta, delta=0.03 * zeta)
            self.assertAlmostEqual(mode['constant'].real, constant,
                                   delta=0.05 * abs(constant))
        with self.assertRaises(ValueError):
            modal.sdof_fit(F, H, (50., 50.3))

    def test_mode_shapes_of_a_simply_supported_beam(self):
        # Shapes sin(n pi x), struck at 0.23 of the length.
        points = np.linspace(0.05, 0.95, 11)
        orders = np.arange(1, 4)
        true = np.sin(np.pi * orders[:, None] * points[None, :])
        atHammer = np.sin(np.pi * orders * 0.23)
        H = modal.frf_from_modes(F, NATURAL, ZETA, true * atHammer[:, None])
        shapes = modal.mode_shapes(F, H, NATURAL)
        self.assertEqual(shapes.shape, (3, 11))
        for index in range(3):
            self.assertGreater(modal.mac(shapes[index], true[index]), 0.999)
            self.assertAlmostEqual(np.max(np.abs(shapes[index])), 1.)
        self.assertLess(modal.mac(shapes[0], true[1]), 0.01)
        self.assertAlmostEqual(modal.mac(true[0], -3 * true[0]), 1.)

    def test_panel_finds_the_beam_and_loses_a_mode_at_its_node(self):
        panel = modal.ModalPanel(show=False)
        self.assertEqual(len(panel.modes), 3)
        for mode, natural in zip(panel.modes, panel.naturalFrequencies):
            self.assertAlmostEqual(mode['frequency'], natural, delta=0.2)
            self.assertAlmostEqual(mode['damping'], 0.01, delta=0.001)
        # The hammer at the middle is on the node of the second mode.
        panel.set(hammer=0.5)
        self.assertEqual([round(mode['frequency']) for mode in panel.modes],
                         [40, 360])
        panel.set(method='peak picking')
        self.assertEqual(len(panel.modes), 2)


if __name__ == '__main__':
    unittest.main()
