"""
Tests for pytta.sea, against the classical results. Each test pins one
rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import sea


class TestSEA(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_one_subsystem_stores_what_it_cannot_dissipate(self):
        # E = P / (w eta): 1 W at 1 kHz with eta = 0.01 is 15.9 mJ.
        energy = sea.solve(1000., [0.01], [[0.]], [1.])
        self.assertAlmostEqual(energy[0], 1 / (2 * np.pi * 1000. * 0.01))

    def test_power_in_equals_power_dissipated(self):
        eta = np.array([0.02, 0.005, 0.01])
        coupling = np.array([[0., 2e-3, 1e-4], [4e-3, 0., 3e-3],
                             [5e-5, 1e-3, 0.]])
        powers = np.array([1., 0.2, 0.])
        energies = sea.solve(500., eta, coupling, powers)
        self.assertAlmostEqual(2 * np.pi * 500. * np.sum(eta * energies),
                               np.sum(powers))
        self.assertTrue(np.all(energies > 0))
        with self.assertRaises(ValueError):
            sea.solve(500., eta, coupling[:2], powers)

    def test_modal_densities_and_loss_factor(self):
        # 50 m3 at 1 kHz: 4 pi 1e6 x 50 / 343^3 = 15.6 modes per hertz.
        self.assertAlmostEqual(float(sea.room_modal_density(1000., 50.)),
                               15.57, places=2)
        # 10 m2 of 0.1 m of concrete: 3^(1/2) x 10 / (0.1 x 3500).
        self.assertAlmostEqual(sea.plate_modal_density(10., 0.1, 3500.),
                               0.0495, places=4)
        # T = 1 s at 1 kHz: 2.2 / 1000.
        self.assertAlmostEqual(float(sea.room_loss_factor(1000., 1.)),
                               2.2e-3, delta=1e-5)

    def test_undamped_subsystems_share_energy_by_their_modes(self):
        # With almost no damping, the energy in each mode ends up the
        # same in the two rooms: E1 / n1 = E2 / n2.
        f, V1, V2 = 1000., 50., 200.
        n1 = sea.room_modal_density(f, V1)
        n2 = sea.room_modal_density(f, V2)
        forward = sea.room_to_room(f, 10., 0.01, V1)
        back = sea.reciprocal(forward, n1, n2)
        self.assertAlmostEqual(back, forward * V1 / V2)
        energies = sea.solve(f, [1e-9, 1e-9], [[0., forward], [back, 0.]],
                             [1., 0.])
        self.assertAlmostEqual(energies[0] / n1, energies[1] / n2,
                               delta=1e-3 * energies[0] / n1)

    def test_two_rooms_give_the_classical_level_difference(self):
        # A partition of 10 m2 with R = 40 dB between rooms of 50 and
        # 60 m3 with T = 0.5 s: D = R + 10 lg(A / S), with
        # A = 0.161 V / T = 19.3 m2, is 42.9 dB.
        f, V1, V2, S, T = 1000., 50., 60., 10., 0.5
        forward = sea.room_to_room(f, S, 1e-4, V1)
        back = sea.reciprocal(forward, sea.room_modal_density(f, V1),
                              sea.room_modal_density(f, V2))
        eta = sea.room_loss_factor(f, T)
        energies = sea.solve(f, [eta, eta], [[0., forward], [back, 0.]],
                             [1., 0.])
        D = sea.room_level(energies[0], V1) - sea.room_level(energies[1], V2)
        classical = 40. + 10 * np.log10(0.161 * V2 / T / S)
        self.assertAlmostEqual(classical, 42.86, places=2)
        self.assertAlmostEqual(float(D), classical, delta=0.1)
        # 1 W in a room of 50 m3 with T = 0.5 s: the level of
        # E = P T / 13.8.
        alone = sea.solve(f, [eta], [[0.]], [1.])
        self.assertAlmostEqual(alone[0], 0.5 / (6 * np.log(10)))

    def test_panel_separates_the_two_paths(self):
        panel = sea.SEAPanel(show=False)
        np.testing.assert_allclose(panel.massLaw, panel.classical, atol=0.3)
        # Both paths together let more through than either alone.
        self.assertTrue(np.all(panel.D <= panel.massLaw + 1e-9))
        self.assertTrue(np.all(panel.D <= panel.resonant + 1e-9))
        # Above the critical frequency the resonant path is the weaker
        # insulation, and more damping in the wall raises it.
        top = sea.BANDS > 2 * panel.values['critical']
        self.assertTrue(np.all(panel.resonant[top] < panel.massLaw[top]))
        before = panel.resonant[top].copy()
        panel.set(damping=0.2)
        self.assertTrue(np.all(panel.resonant[top] > before + 5.))


if __name__ == '__main__':
    unittest.main()
