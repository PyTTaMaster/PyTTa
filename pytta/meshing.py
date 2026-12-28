# -*- coding: utf-8 -*-
"""
Meshes for the finite elements of `pytta.elements`: a free mesh
generator for any plan, and the reading and writing of mesh files.

    * `polygon_mesh` fills a polygon, with holes if any, with triangles
      of about a given size, linear ('tri3') or quadratic ('tri6'). The
      points are placed on the outline at even steps and inside on a
      lattice of equilateral triangles, joined by a Delaunay
      triangulation, and the inner ones are then moved to the middle of
      their neighbours a few times, which evens the triangles out;
    * `quality` rates each triangle, from 1 for an equilateral one down
      to 0 for a flat one;
    * `read_mesh` reads a mesh made elsewhere. Files of Gmsh in its
      format 2.2 in text are read here directly; any other format goes
      through `meshio`, when it is installed. The nodes of each element
      are put in the order of `pytta.elements`, which is not that of
      the files;
    * `write_msh` writes a mesh as a Gmsh file, to look at it there or
      to pass it on;
    * `MeshPanel` is the window: the plan of a room drawn with the
      mouse, meshed, and solved for its modes.

For geometry with curved walls, local refinement, or three dimensions,
make the mesh in a dedicated program such as Gmsh and read it here.

The order of the nodes of Gmsh and of meshio for each element type was
not written from memory: it was taken from meshes of every type made
with Gmsh 5.0, which are kept in tests/data/meshes and read by the tests.

Available functions and window:

    >>> pytta.meshing.polygon_mesh(outline, size)
    >>> pytta.meshing.quality(nodes, cells)
    >>> pytta.meshing.read_mesh(fileName)
    >>> pytta.meshing.write_msh(fileName, nodes, cells)
    >>> pytta.meshing.MeshPanel()
"""

import numpy as np
from scipy.spatial import Delaunay

from . import elements
from .edu._demo import Demo


__all__ = ['polygon_mesh', 'quality', 'read_mesh', 'write_msh',
           'MeshPanel']

# For each element type: the position, in an element of the file, of
# each node of `pytta.elements`. Taken from meshes made with Gmsh 5.0.
_GMSH = {
    'line2': [0, 1], 'line3': [0, 2, 1],
    'tri3': [0, 1, 2], 'tri6': [0, 1, 2, 3, 5, 4],
    'quad4': [0, 1, 3, 2], 'quad8': [0, 4, 1, 7, 5, 3, 6, 2],
    'quad9': [0, 4, 1, 7, 8, 5, 3, 6, 2],
    'tet4': [0, 1, 2, 3], 'tet10': [0, 1, 2, 3, 4, 6, 7, 5, 9, 8],
    'hex8': [0, 1, 3, 2, 4, 5, 7, 6],
    'hex20': [0, 8, 1, 9, 11, 3, 13, 2, 10, 12, 15, 14, 4, 16, 5, 17, 18, 7,
              19, 6],
    'hex27': [0, 8, 1, 9, 20, 11, 3, 13, 2, 10, 21, 12, 22, 26, 23, 15, 24,
              14, 4, 16, 5, 17, 25, 18, 7, 19, 6],
    'wedge6': [0, 1, 2, 3, 4, 5],
}
# The same for the order of meshio, which is that of VTK and differs
# from Gmsh in three types.
_MESHIO = dict(_GMSH)
_MESHIO.update({
    'tet10': [0, 1, 2, 3, 4, 6, 7, 5, 8, 9],
    'hex20': [0, 8, 1, 11, 9, 3, 10, 2, 16, 17, 19, 18, 4, 12, 5, 15, 13, 7,
              14, 6],
    'hex27': [0, 8, 1, 11, 24, 9, 3, 10, 2, 16, 22, 17, 20, 26, 21, 19, 23,
              18, 4, 12, 5, 15, 25, 13, 7, 14, 6],
})
# Element numbers of the Gmsh format, and names of meshio.
_GMSH_CODE = {1: 'line2', 8: 'line3', 2: 'tri3', 9: 'tri6', 3: 'quad4',
              16: 'quad8', 10: 'quad9', 4: 'tet4', 11: 'tet10', 5: 'hex8',
              17: 'hex20', 12: 'hex27', 6: 'wedge6'}
_MESHIO_NAME = {'line': 'line2', 'line3': 'line3', 'triangle': 'tri3',
                'triangle6': 'tri6', 'quad': 'quad4', 'quad8': 'quad8',
                'quad9': 'quad9', 'tetra': 'tet4', 'tetra10': 'tet10',
                'hexahedron': 'hex8', 'hexahedron20': 'hex20',
                'hexahedron27': 'hex27', 'wedge': 'wedge6'}


def _inside(points, outline, holes):
    from matplotlib.path import Path
    inside = Path(outline).contains_points(points)
    for hole in holes:
        inside &= ~Path(hole).contains_points(points)
    return inside


def _distance(points, loops):
    # Distance from each point to the closest side of the loops.
    best = np.full(points.shape[0], np.inf)
    for loop in loops:
        start, end = loop, np.roll(loop, -1, axis=0)
        side = end - start
        length = np.sum(side**2, axis=1)
        along = np.clip(np.einsum('pnd,nd->pn', points[:, None, :]
                                  - start[None, :, :], side) / length, 0, 1)
        closest = start[None, :, :] + along[:, :, None] * side[None, :, :]
        best = np.minimum(best, np.min(np.linalg.norm(
            points[:, None, :] - closest, axis=2), axis=1))
    return best


def _area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_mesh(outline, size, holes=(), kind='tri3', smooth=3):
    """
    Triangles that fill a polygon.

    Parameters (default), (type):
    ------------------------------

        * outline (), (array-like):
            corners of the polygon, (corners, 2), in metres, in order
            around it, without repeating the first;

        * size (), (float):
            wanted length of the sides of the triangles, in metres;

        * holes (()), (list):
            polygons inside the outline that hold no air, e.g. a
            column, each as the outline;

        * kind ('tri3'), (str):
            'tri3', or 'tri6' for triangles with a node in the middle
            of each side;

        * smooth (3), (int):
            times that the inner points are moved to the middle of
            their neighbours;

    Return (type):
    --------------

        * nodes (ndarray):
            (nodes, 2), coordinates in metres;

        * cells (ndarray):
            (triangles, 3 or 6), the nodes of each triangle in the
            order of `pytta.elements`.
    """
    if kind not in ('tri3', 'tri6'):
        raise ValueError("'kind' is 'tri3' or 'tri6'.")
    loops = [np.asarray(outline, dtype=float)] \
        + [np.asarray(hole, dtype=float) for hole in holes]
    if loops[0].shape[0] < 3:
        raise ValueError("The outline needs at least three corners.")
    edge = []
    for loop in loops:
        for start, end in zip(loop, np.roll(loop, -1, axis=0)):
            steps = max(int(round(np.linalg.norm(end - start) / size)), 1)
            edge.append(start + (end - start)
                        * (np.arange(steps) / steps)[:, None])
    edge = np.vstack(edge)
    low, high = loops[0].min(axis=0), loops[0].max(axis=0)
    # Inner points on a lattice of equilateral triangles: every other
    # row is shifted by half a step.
    inner = []
    for row, y in enumerate(np.arange(low[1], high[1] + size,
                                      size * np.sqrt(3) / 2)):
        x = np.arange(low[0] + (0.5 * size if row % 2 else 0.),
                      high[0] + size, size)
        inner.append(np.column_stack([x, np.full(x.size, y)]))
    inner = np.vstack(inner)
    keep = _inside(inner, loops[0], loops[1:]) \
        & (_distance(inner, loops) >= 0.6 * size)
    points = np.vstack([edge, inner[keep]])
    fixed = edge.shape[0]
    for step in range(smooth + 1):
        triangles = Delaunay(points).simplices
        corners = points[triangles]
        centres = corners.mean(axis=1)
        areas = 0.5 * np.abs(np.cross(corners[:, 1] - corners[:, 0],
                                      corners[:, 2] - corners[:, 0]))
        triangles = triangles[_inside(centres, loops[0], loops[1:])
                              & (areas > 1e-4 * size**2)]
        if step == smooth:
            break
        # Each inner point to the mean of the points it is joined to.
        total = np.zeros_like(points)
        count = np.zeros(points.shape[0])
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(total, triangles[:, a], points[triangles[:, b]])
            np.add.at(total, triangles[:, b], points[triangles[:, a]])
            np.add.at(count, triangles[:, a], 1)
            np.add.at(count, triangles[:, b], 1)
        moved = points.copy()
        free = np.arange(points.shape[0]) >= fixed
        free &= count > 0
        moved[free] = total[free] / count[free, None]
        allowed = free & _inside(moved, loops[0], loops[1:]) \
            & (_distance(moved, loops) >= 0.4 * size)
        points[allowed] = moved[allowed]
    # Points that no triangle uses are left out.
    used = np.unique(triangles)
    renumber = -np.ones(points.shape[0], dtype=int)
    renumber[used] = np.arange(used.size)
    nodes, cells = points[used], renumber[triangles]
    if kind == 'tri3':
        return nodes, cells
    middles, extra, columns = {}, [], []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        column = []
        for first, second in zip(cells[:, a], cells[:, b]):
            key = (min(first, second), max(first, second))
            if key not in middles:
                middles[key] = nodes.shape[0] + len(extra)
                extra.append(0.5 * (nodes[first] + nodes[second]))
            column.append(middles[key])
        columns.append(column)
    return (np.vstack([nodes, extra]),
            np.column_stack([cells] + columns))


def quality(nodes, cells):
    """
    Quality of each triangle: twice the radius of its inscribed circle
    over that of its circumscribed circle, 1 for an equilateral
    triangle and 0 for a flat one. Values above 0.5 are good.
    """
    corners = np.asarray(nodes, dtype=float)[np.asarray(cells)[:, :3]]
    a = np.linalg.norm(corners[:, 1] - corners[:, 2], axis=1)
    b = np.linalg.norm(corners[:, 2] - corners[:, 0], axis=1)
    c = np.linalg.norm(corners[:, 0] - corners[:, 1], axis=1)
    s = 0.5 * (a + b + c)
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.nan_to_num(2 * (area / s) / (a * b * c / (4 * area)))


def _collect(nodes, blocks):
    # Sort the element blocks of a file into the elements of the
    # highest dimension and the faces one dimension below.
    if np.allclose(nodes[:, 2], 0.):
        nodes = nodes[:, :2]
    present = [elements.KINDS[kind]['dim'] for kind in blocks]
    if not present:
        raise ValueError("The file has no element of a known type.")
    top = max(present)
    if top == 3 and nodes.shape[1] == 2:
        raise ValueError("Elements of three dimensions on a flat mesh.")
    cells = {kind: data for kind, data in blocks.items()
             if elements.KINDS[kind]['dim'] == top}
    faces = {kind: data for kind, data in blocks.items()
             if elements.KINDS[kind]['dim'] == top - 1}
    # Nodes that no element uses, such as the centres of arcs, go.
    used = np.unique(np.concatenate([data.ravel()
                                     for data in cells.values()]))
    renumber = -np.ones(nodes.shape[0], dtype=int)
    renumber[used] = np.arange(used.size)
    return {'nodes': nodes[used],
            'cells': {kind: renumber[data] for kind, data in cells.items()},
            'faces': {kind: renumber[data] for kind, data in faces.items()
                      if np.all(renumber[data] >= 0)}}


def _read_msh2(lines):
    start = lines.index('$Nodes')
    count = int(lines[start + 1])
    table = np.array([line.split() for line
                      in lines[start + 2:start + 2 + count]], dtype=float)
    number = {int(tag): index for index, tag in enumerate(table[:, 0])}
    start = lines.index('$Elements')
    count = int(lines[start + 1])
    blocks = {}
    for line in lines[start + 2:start + 2 + count]:
        fields = [int(value) for value in line.split()]
        kind = _GMSH_CODE.get(fields[1])
        if kind is None:
            continue
        tags = fields[3 + fields[2]:]
        blocks.setdefault(kind, []).append(
            [number[tags[position]] for position in _GMSH[kind]])
    return _collect(table[:, 1:4], {kind: np.array(data)
                                    for kind, data in blocks.items()})


def read_mesh(fileName):
    """
    Read a mesh file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            a Gmsh file in format 2.2 as text, read directly, or any
            file that `meshio` reads (Gmsh 4, VTK, Abaqus, COMSOL,
            MED, ...), for which meshio has to be installed;

    Return (type):
    --------------

        * mesh (dict):

            - 'nodes': coordinates, (nodes, 2) for a flat mesh in the
              plane z = 0 and (nodes, 3) otherwise;
            - 'cells': for each element type of the highest dimension
              in the file, e.g. 'tri6', the nodes of each element in
              the order of `pytta.elements`, ready for
              `pytta.elements.assemble`;
            - 'faces': the same for the elements one dimension below
              that the file holds, usually its boundary.
    """
    with open(fileName, 'rb') as file:
        head = file.read(200)
    if head.startswith(b'$MeshFormat') and head.split()[1:3] \
            == [b'2.2', b'0']:
        with open(fileName) as file:
            return _read_msh2(file.read().split('\n'))
    try:
        import meshio
    except ImportError as error:
        raise ImportError("Reading this file needs meshio, which is "
                          "installed with 'pip install meshio'. Gmsh "
                          "files saved in format 2.2 as text are read "
                          "without it.") from error
    mesh = meshio.read(fileName)
    blocks = {}
    for block in mesh.cells:
        kind = _MESHIO_NAME.get(block.type)
        if kind is None:
            continue
        data = np.asarray(block.data)[:, _MESHIO[kind]]
        blocks[kind] = np.vstack([blocks[kind], data]) if kind in blocks \
            else data
    points = np.asarray(mesh.points, dtype=float)
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(points.shape[0])])
    return _collect(points, blocks)


def write_msh(fileName, nodes, cells):
    """
    Write a mesh as a Gmsh file, format 2.2 as text.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            name of the file, usually ending in .msh;

        * nodes (), (array-like):
            coordinates, (nodes, 2) or (nodes, 3);

        * cells (), (dict | tuple):
            for each element type, the nodes of each element in the
            order of `pytta.elements`: a dict such as {'tri6': cells},
            or the pair (kind, cells).
    """
    nodes = np.asarray(nodes, dtype=float)
    if not isinstance(cells, dict):
        cells = {cells[0]: cells[1]}
    code = {kind: number for number, kind in _GMSH_CODE.items()}
    lines = ['$MeshFormat', '2.2 0 8', '$EndMeshFormat', '$Nodes',
             str(nodes.shape[0])]
    for index, point in enumerate(nodes):
        point = list(point) + [0.] * (3 - len(point))
        lines.append('%d %.16g %.16g %.16g' % (index + 1, *point))
    lines += ['$EndNodes', '$Elements',
              str(sum(len(data) for data in cells.values()))]
    index = 0
    for kind, data in cells.items():
        back = np.argsort(_GMSH[kind])
        for cell in np.asarray(data)[:, back]:
            index += 1
            lines.append('%d %d 2 1 1 %s' % (
                index, code[kind], ' '.join(str(node + 1) for node in cell)))
    lines += ['$EndElements', '']
    with open(fileName, 'w') as file:
        file.write('\n'.join(lines))


#: Rooms of the panel: outline and holes, in metres.
SHAPES = {
    'rectangle': ([(0., 0.), (6., 0.), (6., 4.), (0., 4.)], []),
    'L shape': ([(0., 0.), (6., 0.), (6., 2.), (3., 2.), (3., 4.),
                 (0., 4.)], []),
    'slanted wall': ([(0., 0.), (6., 0.), (5., 4.), (0., 3.)], []),
    'with a column': ([(0., 0.), (6., 0.), (6., 4.), (0., 4.)],
                      [[(2.5, 1.5), (3.5, 1.5), (3.5, 2.5), (2.5, 2.5)]]),
}


class MeshPanel(Demo):
    """
    Draw the plan of a room, mesh it and see its modes.

    With the mouse, on the plan:

        * drag a corner to move it;
        * double-click on a wall to add a corner there;
        * right-click on a corner to remove it.

    The room is meshed again after each change, with triangles of the
    size and of the type chosen, and its modes are computed. The title
    gives the number of nodes and triangles, the poorest triangle, and
    the frequency of the mode shown.

    At the foot of the window, the name of a mesh file with two
    buttons: Open shows a mesh made elsewhere in place of the drawn
    room, and Save writes the mesh shown as a Gmsh file. `load` and
    `save` do the same from a script.

    Everything the mouse does is also a method (`press`, `drag`,
    `release`), so that the window can be driven from a script.
    """

    title = 'Mesh a room'
    figureSize = (10.5, 7)
    sliders = (('size', 'Size of the triangles [m]', 0.15, 1., 0.4, 0.05),
               ('mode', 'Mode shown', 1., 10., 1., 1.))
    choices = (('shape', 'Start from', tuple(SHAPES)),
               ('kind', 'Triangles', ('tri3', 'tri6')),
               ('view', 'View', ('mode', 'mesh')))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self._shape, self._grabbed, self.loaded = None, None, None
        canvas = self.figure.canvas
        canvas.mpl_connect('button_press_event', self._on_press)
        canvas.mpl_connect('motion_notify_event', self._on_motion)
        canvas.mpl_connect('button_release_event', self._on_release)
        # A line at the foot of the window for a mesh file: its name,
        # and buttons to open it and to save the mesh shown.
        from matplotlib.widgets import Button, TextBox
        self._fileBox = TextBox(self.figure.add_axes([0.20, 0.006, 0.44,
                                                      0.03]),
                                'Mesh file ', initial='room.msh')
        self._openButton = Button(self.figure.add_axes([0.66, 0.006, 0.08,
                                                        0.03]), 'Open')
        self._saveButton = Button(self.figure.add_axes([0.75, 0.006, 0.08,
                                                        0.03]), 'Save')
        self._openButton.on_clicked(lambda event: self.open_file())
        self._saveButton.on_clicked(lambda event: self.save_file())
        self.message = ''

    # The mouse ------------------------------------------------------------

    def _on_press(self, event):
        if event.inaxes is self.axes and event.xdata is not None:
            self.press(event.xdata, event.ydata, event.button,
                       bool(event.dblclick))

    def _on_motion(self, event):
        if self._grabbed is not None and event.inaxes is self.axes \
                and event.xdata is not None:
            self.drag(event.xdata, event.ydata)

    def _on_release(self, event):
        self.release()

    def _closest(self, x, y):
        distance = np.linalg.norm(self.outline - np.array([x, y]), axis=1)
        index = int(np.argmin(distance))
        return index, float(distance[index])

    def press(self, x, y, button=1, double=False):
        """A press of the mouse at a point of the plan: `button` 1 on a
        corner grabs it, 3 removes it, and `double` on a wall adds a
        corner."""
        index, distance = self._closest(x, y)
        reach = 0.04 * np.ptp(self.outline, axis=0).max() + 0.1
        if button == 3:
            if distance < reach and self.outline.shape[0] > 3:
                self.outline = np.delete(self.outline, index, axis=0)
                self._remesh()
        elif double:
            # Into the wall that passes closest to the point.
            point = np.array([x, y])
            start, end = self.outline, np.roll(self.outline, -1, axis=0)
            side = end - start
            along = np.clip(np.einsum('nd,nd->n', point - start, side)
                            / np.sum(side**2, axis=1), 0, 1)
            foot = start + along[:, None] * side
            wall = int(np.argmin(np.linalg.norm(foot - point, axis=1)))
            self.outline = np.insert(self.outline, wall + 1, foot[wall],
                                     axis=0)
            self._remesh()
        elif distance < reach:
            self._grabbed = index

    def drag(self, x, y):
        """Move the corner that was grabbed to a point."""
        if self._grabbed is not None:
            self.outline[self._grabbed] = (x, y)
            self._handles.set_data(self.outline[:, 0], self.outline[:, 1])
            self.figure.canvas.draw_idle()

    def release(self):
        """Let go of the corner, and mesh the room again."""
        if self._grabbed is not None:
            self._grabbed = None
            self._remesh()

    def _remesh(self):
        self.loaded = None
        self.message = ''
        self.draw()
        self._translate_plots()
        self._apply_theme()
        self.figure.canvas.draw_idle()

    # Files ----------------------------------------------------------------

    def load(self, fileName):
        """Show a mesh read from a file with `read_mesh`, of two
        dimensions, in place of the drawn room."""
        mesh = read_mesh(fileName)
        if mesh['nodes'].shape[1] != 2:
            raise ValueError("The window shows meshes of two dimensions.")
        self.loaded = mesh
        self.draw()
        self._translate_plots()
        self._apply_theme()
        self.figure.canvas.draw_idle()

    def save(self, fileName):
        """Write the mesh shown as a Gmsh file."""
        write_msh(fileName, self.nodes, self.cells)

    def _tell(self, message):
        self.message = message
        self.draw()
        self._translate_plots()
        self._apply_theme()
        self.figure.canvas.draw_idle()

    def open_file(self):
        """What the Open button does: show the mesh of the file named
        in the box, or say why it could not be read."""
        name = self._fileBox.text.strip()
        try:
            self.message = ''
            self.load(name)
            self._tell('Opened %s' % name)
        except Exception as error:
            self._tell('Could not open %s: %s' % (name, error))

    def save_file(self):
        """What the Save button does: write the mesh shown to the file
        named in the box."""
        name = self._fileBox.text.strip()
        try:
            self.save(name)
            self._tell('Saved %s' % name)
        except Exception as error:
            self._tell('Could not save %s: %s' % (name, error))

    # Drawing ---------------------------------------------------------------

    def draw(self):
        import matplotlib.tri as mtri
        if self.values['shape'] != self._shape:
            # Another starting shape: the corners go back to it.
            self._shape = self.values['shape']
            outline, holes = SHAPES[self._shape]
            self.outline = np.array(outline, dtype=float)
            self.holes = [np.array(hole, dtype=float) for hole in holes]
            self.loaded = None
        if self.loaded is not None:
            self.nodes, self.cells = self.loaded['nodes'], \
                self.loaded['cells']
        else:
            kind = self.values['kind']
            nodes, cells = polygon_mesh(self.outline, self.values['size'],
                                        self.holes, kind)
            self.nodes, self.cells = nodes, {kind: cells}
        size = self.nodes.shape[0]
        K = M = 0.
        for kind, cells in self.cells.items():
            stiffness, mass = elements.assemble(self.nodes, cells, kind)
            K, M = K + stiffness, M + mass
        self.area = float(M.sum())
        count = int(min(10, size - 2))
        self.frequencies, shapes = elements.modes(K, M, count)
        index = min(int(self.values['mode']), count) - 1
        triangles = np.vstack([cells[:, :3] for kind, cells
                               in self.cells.items()
                               if kind.startswith('tri')] or
                              [np.zeros((0, 3), dtype=int)])
        self.poorest = float(np.min(quality(self.nodes, triangles))) \
            if triangles.size else float('nan')
        axes = self.axes
        axes.clear()
        triangulation = mtri.Triangulation(self.nodes[:, 0],
                                           self.nodes[:, 1])
        # The triangles of the picture are those of the mesh where it is
        # made of triangles, and are kept inside the room otherwise.
        if triangles.size and self.loaded is None \
                and self.values['kind'] == 'tri3':
            triangulation = mtri.Triangulation(self.nodes[:, 0],
                                               self.nodes[:, 1], triangles)
        elif self.loaded is None:
            centres = self.nodes[triangulation.triangles].mean(axis=1)
            triangulation.set_mask(~_inside(centres, self.outline,
                                            self.holes))
        if self.values['view'] == 'mode':
            axes.tripcolor(triangulation, shapes[index], shading='gouraud',
                           cmap='RdBu_r', vmin=-1, vmax=1)
        for kind, cells in self.cells.items():
            reference = elements.KINDS[kind]['nodes']
            corners = np.flatnonzero(np.all(
                np.isclose(reference, 0.) | np.isclose(reference, 1.),
                axis=1))
            if corners.size == 4:
                corners = corners[[0, 1, 3, 2]]
            for cell in cells:
                ring = self.nodes[cell[list(corners) + [corners[0]]]]
                axes.plot(ring[:, 0], ring[:, 1], color='#4a148c',
                          linewidth=0.5 if self.values['view'] == 'mode'
                          else 0.9, alpha=0.6)
        if self.values['view'] == 'mesh':
            axes.plot(self.nodes[:, 0], self.nodes[:, 1], '.',
                      color='#4a148c', markersize=3)
        if self.loaded is None:
            for loop in [self.outline] + self.holes:
                closed = np.vstack([loop, loop[:1]])
                axes.plot(closed[:, 0], closed[:, 1], color='C1',
                          linewidth=1.8)
            self._handles, = axes.plot(self.outline[:, 0],
                                       self.outline[:, 1], 'o', color='C1',
                                       markersize=9, markeredgecolor='w')
        axes.set_aspect('equal')
        hint = 'drag a corner; double-click a wall to add one; ' \
            'right-click a corner to remove it'
        axes.set_xlabel('x [m]     (%s)' % (self.message or hint)
                        if self.loaded is None or self.message
                        else 'x [m]')
        axes.set_ylabel('y [m]')
        axes.set_title('%d nodes, %d elements, area %.1f m2, poorest '
                       'triangle %.2f.   Mode %d: %.1f Hz' % (
                           size, sum(len(c) for c in self.cells.values()),
                           self.area, self.poorest, index + 1,
                           self.frequencies[index]), fontsize=9)
