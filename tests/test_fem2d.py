"""
Tests for pytta.fem2d, against the modes of a rectangle. Each test pins
one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import fem2d

LX, LY = 5., 3.


def exact(count):
    # Natural frequencies of a rectangle with rigid walls.
    orders = [(nx, ny) for nx in range(12) for ny in range(12)
              if nx + ny > 0]
    return np.sort([343. / 2 * np.hypot(nx / LX, ny / LY)
                    for nx, ny in orders])[:count]


class TestFEM2D(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_mesh_of_a_rectangle(self):
        nodes, triangles, edges = fem2d.rectangle_mesh(LX, LY, 10, 6)
        self.assertEqual(nodes.shape, (11 * 7, 2))
        self.assertEqual(triangles.shape, (2 * 10 * 6, 3))
        self.assertEqual(edges.shape, (2 * (10 + 6), 2))
        np.testing.assert_allclose(nodes.max(axis=0), [LX, LY])
        # The matrices hold the area, and a uniform pressure costs no
        # stiffness.
        K, M = fem2d.assemble(nodes, triangles)
        self.assertAlmostEqual(M.sum(), LX * LY)
        np.testing.assert_allclose(K @ np.ones(nodes.shape[0]), 0.,
                                   atol=1e-12)
        self.assertAlmostEqual(fem2d.boundary_mass(nodes, edges).sum(),
                               2 * (LX + LY))

    def test_modes_of_a_rectangle(self):
        # The first eight natural frequencies within 1 %, from 34.3 Hz.
        nodes, triangles, _ = fem2d.rectangle_mesh(LX, LY, 30, 18)
        frequencies, shapes = fem2d.modes(nodes, triangles, 8)
        np.testing.assert_allclose(frequencies, exact(8), rtol=0.01)
        self.assertAlmostEqual(frequencies[0], 34.3, delta=0.1)
        # The first mode is cos(pi x / Lx), the same along y.
        expected = np.cos(np.pi * nodes[:, 0] / LX)
        correlation = abs(np.dot(shapes[0], expected)) \
            / np.linalg.norm(shapes[0]) / np.linalg.norm(expected)
        self.assertGreater(correlation, 0.9999)
        self.assertAlmostEqual(np.max(np.abs(shapes[0])), 1.)

    def test_error_falls_with_the_square_of_the_element_size(self):
        errors = []
        for cells in (10, 20):
            nodes, triangles, _ = fem2d.rectangle_mesh(LX, LY, cells,
                                                       cells * 3 // 5)
            frequencies, _ = fem2d.modes(nodes, triangles, 4)
            errors.append(abs(frequencies[3] - exact(4)[3]))
        self.assertAlmostEqual(errors[0] / errors[1], 4., delta=0.6)

    def test_room_of_another_shape(self):
        # An L-shaped room, a square of 4 m without one quarter. Its
        # first mode is lower than that of the full square, because
        # sound has to go around the corner; no formula gives it.
        cells = np.ones((20, 20), dtype=bool)
        cells[10:, 10:] = False
        nodes, triangles, edges = fem2d.grid_mesh(cells, 0.2)
        self.assertEqual(triangles.shape[0], 2 * 300)
        K, M = fem2d.assemble(nodes, triangles)
        self.assertAlmostEqual(M.sum(), 12.)
        self.assertAlmostEqual(fem2d.boundary_mass(nodes, edges).sum(), 16.)
        frequencies, _ = fem2d.modes(nodes, triangles, 3)
        self.assertLess(frequencies[0], 343. / (2 * 4.) - 5.)
        self.assertGreater(frequencies[0], 20.)

    def test_response_to_a_source(self):
        nodes, triangles, edges = fem2d.rectangle_mesh(LX, LY, 30, 18)
        corner = int(np.argmin(np.linalg.norm(nodes - [LX, LY], axis=1)))

        def level(frequency, **options):
            pressure = fem2d.harmonic(nodes, triangles, frequency, (0., 0.),
                                      **options)
            return 20 * np.log10(abs(pressure[corner]))
        # A peak at the first mode, 34.3 Hz, against 45 Hz between
        # modes, and a lower one with absorbing walls.
        on = level(34.3, damping=0.01)
        self.assertGreater(on, level(45., damping=0.01) + 15.)
        self.assertLess(level(34.3, edges=edges, admittance=0.2), on - 5.)
        # Source and receiver can be swapped.
        there = fem2d.harmonic(nodes, triangles, 60., 0, damping=0.01)[corner]
        back = fem2d.harmonic(nodes, triangles, 60., corner, damping=0.01)[0]
        self.assertAlmostEqual(there, back)

    def test_panel_shows_modes_and_response(self):
        panel = fem2d.FEMPanel(show=False)
        # 6 m by 4 m: the first mode along the length at 28.6 Hz.
        self.assertAlmostEqual(panel.frequencies[0], 343. / 12., delta=0.2)
        first = panel.frequencies[0]
        panel.set(room='L shape')
        self.assertLess(panel.frequencies[0], first)
        panel.set(room='with a column', mode=3.)
        self.assertAlmostEqual(np.max(np.abs(panel.field)), 1.)
        panel.set(view='response', frequency=60.)
        self.assertTrue(np.all(np.isfinite(panel.field)))


if __name__ == '__main__':
    unittest.main()
