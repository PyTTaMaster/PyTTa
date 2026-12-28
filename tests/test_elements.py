"""
Tests for pytta.elements: every element type against exact integrals
and against the modes of a rectangle or a box. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import elements as el

FLAT = ('tri3', 'tri6', 'quad4', 'quad8', 'quad9')
SOLID = ('tet4', 'tet10', 'hex8', 'hex20', 'hex27', 'wedge6')
QUADRATIC = ('tri6', 'quad8', 'quad9', 'tet10', 'hex20', 'hex27')
SIZE = {2: (5., 3.), 3: (5., 4., 3.)}


def mesh(kind, cells=3):
    lengths = SIZE[el.KINDS[kind]['dim']]
    return el._mesh([cells] * len(lengths), lengths, kind), lengths


def exact(lengths, count):
    return el._exact(lengths, count)


class TestElements(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_shape_functions_interpolate(self):
        # Each is 1 at its node and 0 at the others, they add to 1
        # everywhere, and their derivatives add to 0.
        rng = np.random.default_rng(0)
        for kind, element in el.KINDS.items():
            N, _ = el.shape(kind, element['nodes'])
            np.testing.assert_allclose(N, np.eye(N.shape[0]), atol=1e-10)
            inside = rng.uniform(0.05, 0.3, (5, element['dim']))
            N, dN = el.shape(kind, inside)
            np.testing.assert_allclose(N.sum(axis=1), 1.)
            np.testing.assert_allclose(dN.sum(axis=1), 0., atol=1e-10)
        self.assertEqual(sorted(el.KINDS), sorted(
            FLAT + SOLID + ('line2', 'line3')))
        with self.assertRaises(ValueError):
            el.shape('hex64', [[0., 0., 0.]])

    def test_matrices_integrate_exactly(self):
        for kind in FLAT + SOLID:
            (nodes, cells), lengths = mesh(kind)
            K, M = el.assemble(nodes, cells, kind)
            volume = np.prod(lengths)
            ones = np.ones(nodes.shape[0])
            # The mass matrix holds the volume, and a uniform pressure
            # has no stiffness.
            self.assertAlmostEqual(ones @ (M @ ones), volume, msg=kind)
            np.testing.assert_allclose(K @ ones, 0., atol=1e-9)
            # p = x: the integral of its gradient squared is the volume,
            # and of p squared is Lx^2 / 3 times it.
            x = nodes[:, 0]
            self.assertAlmostEqual(x @ (K @ x), volume, msg=kind)
            self.assertAlmostEqual(x @ (M @ x), volume * lengths[0]**2 / 3,
                                   msg=kind)
            if kind in QUADRATIC:
                # p = x y: grad^2 = x^2 + y^2, exact for the quadratic
                # types.
                xy = nodes[:, 0] * nodes[:, 1]
                expected = volume * (lengths[0]**2 + lengths[1]**2) / 3
                self.assertAlmostEqual(xy @ (K @ xy), expected, msg=kind)

    def test_a_distorted_mesh_still_holds_a_linear_field(self):
        # The patch test: with the inner nodes moved about, a pressure
        # that is linear in space is still in balance at every inner
        # node. Middle nodes move with their corners, so that the sides
        # stay straight.
        rng = np.random.default_rng(1)
        for kind in ('tri3', 'quad4', 'tet4', 'hex8', 'wedge6'):
            (nodes, cells), lengths = mesh(kind, 4)
            inner = np.all((nodes > 1e-9) & (nodes < np.array(lengths)
                                             - 1e-9), axis=1)
            moved = nodes.copy()
            moved[inner] += rng.uniform(-0.1, 0.1, (inner.sum(),
                                                    nodes.shape[1]))
            K, _ = el.assemble(moved, cells, kind)
            field = moved @ np.arange(1., nodes.shape[1] + 1)
            np.testing.assert_allclose((K @ field)[inner], 0., atol=1e-9)

    def test_modes_of_a_room_with_every_type(self):
        # The first four natural frequencies of a rectangle or a box
        # with 4 cells along each side: within 12 % with linear
        # elements, and within 0.5 % with quadratic ones on the same
        # cells.
        for kind in FLAT + SOLID:
            (nodes, cells), lengths = mesh(kind, 4)
            frequencies, shapes = el.modes(*el.assemble(nodes, cells, kind),
                                           4)
            error = np.max(np.abs(frequencies / exact(lengths, 4) - 1))
            self.assertLess(error, 0.005 if kind in QUADRATIC else 0.12,
                            kind)
            self.assertEqual(shapes.shape, (4, nodes.shape[0]))

    def test_order_of_convergence(self):
        # Halving the element size divides the error of a natural
        # frequency by 4 for linear types and by 16 for quadratic ones.
        for kind, order in (('tri3', 4.), ('quad4', 4.), ('tri6', 16.),
                            ('quad9', 16.), ('hex8', 4.), ('hex20', 16.)):
            errors = []
            for cells in (3, 6):
                (nodes, connectivity), lengths = mesh(kind, cells)
                frequencies, _ = el.modes(
                    *el.assemble(nodes, connectivity, kind), 2)
                errors.append(abs(frequencies[1] / exact(lengths, 2)[1] - 1))
            self.assertAlmostEqual(errors[0] / errors[1], order,
                                   delta=0.3 * order, msg=kind)

    def test_boundary_faces_and_their_mass(self):
        # The faces on the boundary add to the perimeter of the
        # rectangle or to the surface of the box, whatever the type.
        for kind in FLAT + SOLID:
            (nodes, cells), lengths = mesh(kind)
            faces = el.boundary(cells, kind)
            total = 0.
            for faceKind, group in faces.items():
                matrix = el.boundary_mass(nodes, group, faceKind)
                total += matrix.sum()
            if len(lengths) == 2:
                expected = 2 * sum(lengths)
            else:
                a, b, c = lengths
                expected = 2 * (a * b + b * c + c * a)
            self.assertAlmostEqual(total, expected, msg=kind)
        # A mesh of 3 by 3 quadrilaterals has 12 edges on its boundary,
        # and the prisms have triangles and quadrilaterals.
        (nodes, cells), _ = mesh('quad8')
        self.assertEqual(el.boundary(cells, 'quad8')['line3'].shape, (12, 3))
        (nodes, cells), _ = mesh('wedge6')
        self.assertEqual(sorted(el.boundary(cells, 'wedge6')),
                         ['quad4', 'tri3'])

    def test_meshes_share_their_middle_nodes(self):
        # 3 by 3 cells: 16 corner nodes; with the middles of the sides
        # 40, and with the centres 49. A box of hexahedra of 20 nodes
        # has no node inside its faces.
        self.assertEqual(el.rectangle(1., 1., 3, 3, 'quad4')[0].shape[0], 16)
        self.assertEqual(el.rectangle(1., 1., 3, 3, 'quad8')[0].shape[0], 40)
        self.assertEqual(el.rectangle(1., 1., 3, 3, 'quad9')[0].shape[0], 49)
        self.assertEqual(el.rectangle(1., 1., 3, 3, 'tri6')[0].shape[0], 49)
        self.assertEqual(el.box(1., 1., 1., 2, 2, 2, 'hex27')[0].shape[0],
                         125)
        self.assertEqual(el.box(1., 1., 1., 2, 2, 2, 'hex20')[0].shape[0],
                         81)
        self.assertEqual(el.box(1., 1., 1., 2, 2, 2, 'tet4')[1].shape,
                         (48, 4))
        with self.assertRaises(ValueError):
            el.rectangle(1., 1., 2, 2, 'hex8')

    def test_panels_compare_the_types(self):
        panel = el.ElementsPanel(show=False)
        linear = panel.error
        panel.set(kind='tri6')
        self.assertLess(panel.error, 0.1 * linear)
        panel.set(kind='quad9', cells=3.)
        self.assertEqual(panel.numNodes, 7 * 5)
        solid = el.SolidElementsPanel(show=False, kind='hex8')
        coarse = solid.error
        solid.set(kind='hex27')
        self.assertLess(solid.error, 0.1 * coarse)
        solid.set(kind='wedge6')
        self.assertLess(solid.error, 0.1)


if __name__ == '__main__':
    unittest.main()
