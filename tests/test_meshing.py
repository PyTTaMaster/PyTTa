"""
Tests for pytta.meshing: the free mesh generator, and the reading of
meshes of every element type made with Gmsh, kept in tests/data/meshes.
Each test pins one rule.
"""
import glob
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import elements, meshing

try:
    import meshio
except ImportError:  # pragma: no cover
    meshio = None

FILES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), 'data',
                                      'meshes', '*.msh')))
QUADRATIC = ('tri6', 'quad8', 'quad9', 'tet10', 'hex20', 'hex27')
L_SHAPE = [(0., 0.), (6., 0.), (6., 2.), (3., 2.), (3., 4.), (0., 4.)]
COLUMN = [(2.5, 1.5), (3.5, 1.5), (3.5, 2.5), (2.5, 2.5)]


def matrices(mesh):
    K = M = 0.
    for kind, cells in mesh['cells'].items():
        stiffness, mass = elements.assemble(mesh['nodes'], cells, kind)
        K, M = K + stiffness, M + mass
    return K, M


def measure(nodes, cells, kind):
    # Area and perimeter of a mesh, from its matrices.
    _, M = elements.assemble(nodes, cells, kind)
    sides = elements.boundary(cells, kind)
    return M.sum(), sum(elements.boundary_mass(nodes, group, face).sum()
                        for face, group in sides.items())


class TestMeshing(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_mesh_fills_the_polygon_and_nothing_else(self):
        # An L-shaped room with a column in it: the triangles add to its
        # area, their outer sides to its perimeter with that of the
        # column, and no node is inside the column.
        hole = [(1., 1.), (2., 1.), (2., 1.6), (1., 1.6)]
        for kind in ('tri3', 'tri6'):
            nodes, cells = meshing.polygon_mesh(L_SHAPE, 0.3, [hole], kind)
            area, perimeter = measure(nodes, cells, kind)
            self.assertAlmostEqual(area, 18. - 0.6, places=9)
            self.assertAlmostEqual(perimeter, 20. + 3.2, places=9)
            inside = (nodes[:, 0] > 1.01) & (nodes[:, 0] < 1.99) \
                & (nodes[:, 1] > 1.01) & (nodes[:, 1] < 1.59)
            self.assertFalse(np.any(inside))
        with self.assertRaises(ValueError):
            meshing.polygon_mesh(L_SHAPE, 0.3, kind='quad4')

    def test_triangles_are_well_shaped_and_of_the_size_asked(self):
        nodes, cells = meshing.polygon_mesh(L_SHAPE, 0.4)
        ratings = meshing.quality(nodes, cells)
        self.assertGreater(ratings.min(), 0.5)
        self.assertGreater(ratings.mean(), 0.9)
        corners = nodes[cells]
        sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
        self.assertAlmostEqual(sides.mean(), 0.4, delta=0.05)
        # An equilateral triangle rates 1 and a flat one 0.
        flat = meshing.quality([[0., 0.], [1., 0.], [0.5, 3**0.5 / 2],
                                [2., 0.]], [[0, 1, 2], [0, 1, 3]])
        np.testing.assert_allclose(flat, [1., 0.], atol=1e-9)
        # Half the size, about four times the triangles.
        fine, _ = meshing.polygon_mesh(L_SHAPE, 0.2)[1].shape
        self.assertAlmostEqual(fine / cells.shape[0], 4., delta=0.5)

    def test_quadratic_triangles_share_the_middle_of_each_side(self):
        nodes3, cells3 = meshing.polygon_mesh(L_SHAPE, 0.4)
        nodes6, cells6 = meshing.polygon_mesh(L_SHAPE, 0.4, kind='tri6')
        sides = set()
        for a, b in ((0, 1), (0, 2), (1, 2)):
            sides |= {tuple(sorted(pair)) for pair in cells3[:, [a, b]]}
        self.assertEqual(nodes6.shape[0], nodes3.shape[0] + len(sides))
        np.testing.assert_array_equal(cells6[:, :3], cells3)
        np.testing.assert_allclose(nodes6[cells6[:, 3]], 0.5 * (
            nodes3[cells3[:, 0]] + nodes3[cells3[:, 1]]))

    def test_modes_on_a_free_mesh(self):
        # A rectangle of 5 m by 3 m meshed freely: the first four
        # natural frequencies within 1.5 % with linear triangles and
        # within 0.05 % with quadratic ones.
        outline = [(0., 0.), (5., 0.), (5., 3.), (0., 3.)]
        exact = elements._exact((5., 3.), 4)
        for kind, tolerance in (('tri3', 0.015), ('tri6', 5e-4)):
            nodes, cells = meshing.polygon_mesh(outline, 0.4, kind=kind)
            frequencies, _ = elements.modes(
                *elements.assemble(nodes, cells, kind), 4)
            self.assertLess(np.max(np.abs(frequencies / exact - 1)),
                            tolerance, kind)

    def test_meshes_of_gmsh_are_read_in_the_order_of_the_elements(self):
        # One file for each element type, of a rectangle of 5 m by 3 m
        # or of a box of 5 m by 4 m by 3 m. With the nodes of an element
        # in a wrong order its shape is wrong, and neither the volume
        # nor the modes come out.
        self.assertEqual(len(FILES), 11)
        for path in FILES:
            kind = os.path.basename(path)[:-4]
            mesh = meshing.read_mesh(path)
            self.assertEqual(list(mesh['cells']), [kind])
            flat = elements.KINDS[kind]['dim'] == 2
            self.assertEqual(mesh['nodes'].shape[1], 2 if flat else 3)
            K, M = matrices(mesh)
            self.assertAlmostEqual(M.sum(), 15. if flat else 60., places=8,
                                   msg=kind)
            lengths = (5., 3.) if flat else (5., 4., 3.)
            frequencies, _ = elements.modes(K, M, 2)
            error = np.max(np.abs(frequencies / elements._exact(lengths, 2)
                                  - 1))
            # The files are coarse: a few elements along each side.
            self.assertLess(error, 0.01 if kind in QUADRATIC else 0.15, kind)
            # The boundary that the file holds adds to the perimeter or
            # to the surface.
            total = sum(elements.boundary_mass(mesh['nodes'], faces,
                                               face).sum()
                        for face, faces in mesh['faces'].items())
            self.assertAlmostEqual(total, 16. if flat else 94., places=8,
                                   msg=kind)

    @unittest.skipIf(meshio is None, 'meshio is not installed')
    def test_meshio_gives_the_same_meshes(self):
        # The same files through meshio, which has its own order of the
        # nodes for three of the types: written again in its VTK format
        # and read back, they have the same volume and modes.
        with tempfile.TemporaryDirectory() as folder:
            for path in FILES:
                kind = os.path.basename(path)[:-4]
                other = os.path.join(folder, kind + '.vtu')
                meshio.write(other, meshio.read(path))
                native, through = meshing.read_mesh(path), \
                    meshing.read_mesh(other)
                self.assertEqual(list(through['cells']), [kind])
                K, M = matrices(through)
                reference = matrices(native)
                self.assertAlmostEqual(M.sum(), reference[1].sum(), places=8,
                                       msg=kind)
                np.testing.assert_allclose(
                    elements.modes(K, M, 2)[0],
                    elements.modes(*reference, 2)[0], rtol=1e-8)

    def test_written_file_is_read_back_the_same(self):
        nodes, cells = meshing.polygon_mesh(L_SHAPE, 0.5, [COLUMN], 'tri6')
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'room.msh')
            meshing.write_msh(path, nodes, ('tri6', cells))
            back = meshing.read_mesh(path)
        np.testing.assert_allclose(back['nodes'], nodes)
        np.testing.assert_array_equal(back['cells']['tri6'], cells)

    def test_window_is_driven_by_the_mouse(self):
        panel = meshing.MeshPanel(show=False)
        self.assertAlmostEqual(panel.area, 24.)
        self.assertAlmostEqual(panel.frequencies[0], 343. / 12., delta=0.3)
        # Drag the corner at (6, 4) to (8, 4): the room grows by 4 m2.
        panel.press(6., 4.)
        panel.drag(8., 4.)
        panel.release()
        self.assertAlmostEqual(panel.area, 28.)
        # A double click on the wall y = 0 adds a corner, which is then
        # dragged out; a right click on it removes it again.
        corners = panel.outline.shape[0]
        panel.press(3., 0., double=True)
        self.assertEqual(panel.outline.shape[0], corners + 1)
        panel.press(3., 0.)
        panel.drag(3., -1.)
        panel.release()
        self.assertAlmostEqual(panel.area, 28. + 3.)
        panel.press(3., -1., button=3)
        self.assertAlmostEqual(panel.area, 28.)
        # A click away from every corner does nothing.
        panel.press(3., 2.)
        panel.drag(0., 0.)
        panel.release()
        self.assertAlmostEqual(panel.area, 28.)

    def test_window_choices_and_files(self):
        panel = meshing.MeshPanel(show=False, shape='with a column')
        self.assertAlmostEqual(panel.area, 23.)
        coarse = panel.nodes.shape[0]
        panel.set(kind='tri6')
        self.assertGreater(panel.nodes.shape[0], 3 * coarse)
        panel.set(size=0.8, view='mesh', mode=3.)
        self.assertLess(panel.nodes.shape[0], coarse * 4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'room.msh')
            panel.save(path)
            self.assertEqual(list(meshing.read_mesh(path)['cells']),
                             ['tri6'])
        # A mesh of quadrilaterals made elsewhere is shown and solved.
        quads = [path for path in FILES if path.endswith('quad9.msh')][0]
        panel.load(quads)
        self.assertAlmostEqual(panel.area, 15.)
        self.assertAlmostEqual(panel.frequencies[0], 34.3, delta=0.1)
        # Another starting shape takes the drawn room back.
        panel.set(shape='L shape')
        self.assertAlmostEqual(panel.area, 18.)

    def test_open_and_save_buttons(self):
        panel = meshing.MeshPanel(show=False)
        self.assertIn('drag a corner', panel.axes.get_xlabel())
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'mine.msh')
            panel._fileBox.set_val(path)
            panel.save_file()
            self.assertTrue(os.path.exists(path))
            self.assertIn('Saved', panel.axes.get_xlabel())
            # Drawn again differently, and the saved one opened back.
            panel.press(6., 4.)
            panel.drag(9., 4.)
            panel.release()
            self.assertAlmostEqual(panel.area, 30.)
            panel.open_file()
            self.assertAlmostEqual(panel.area, 24.)
            self.assertIn('Opened', panel.axes.get_xlabel())
            # A file that is not there is reported, not raised.
            panel._fileBox.set_val(os.path.join(folder, 'missing.msh'))
            panel.open_file()
            self.assertIn('Could not open', panel.axes.get_xlabel())


if __name__ == '__main__':
    unittest.main()
