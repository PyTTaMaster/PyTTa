# -*- coding: utf-8 -*-
"""
Finite elements in two dimensions for the sound field of a room at low
frequencies: its modes, and its response to a source.

The plan of the room is cut into triangles. Inside each one the sound
pressure is a plane through its values at the three corners, and the
Helmholtz equation becomes a system of equations for the values at the
nodes,

    (K - k^2 M + j k beta M_b) p = j w rho0 q

with the stiffness matrix K and the mass matrix M of the air, the mass
matrix M_b of the walls that absorb, with their normalized admittance
beta = rho0 c0 / Z, and the sources q. Without sources and with rigid
walls, the values of k for which the system has a solution are the
modes of the room.

Unlike the formulas for a rectangular room, the method takes any shape:
an L-shaped room, a room with a column, a recess. It is exact in the
limit of small triangles; with linear triangles the error of a natural
frequency falls with the square of their size, and some eight triangles
per wavelength keep it near 1 %.

    * `grid_mesh` and `rectangle_mesh` make the mesh from a plan drawn
      in square cells;
    * `assemble` builds K and M, and `boundary_mass` M_b;
    * `modes` gives the natural frequencies and the mode shapes;
    * `harmonic` gives the pressure at every node for a point source at
      one frequency, with absorbing walls.

It is in two dimensions, the plan of a room whose height does not
matter at the frequency in question (below c0 / (2 H) nothing changes
along the height). `pytta.fem`, in #122 of this repository, has the
same method in three dimensions with tetrahedra.

The formulation is the standard one of the finite element method for
acoustics (as in Ihlenburg, "Finite element analysis of acoustic
scattering"), with the element matrices of the linear triangle, written
from memory and checked by the tests against the modes of a rectangle.

Available functions and window:

    >>> pytta.fem2d.rectangle_mesh(Lx, Ly, nx, ny)
    >>> pytta.fem2d.grid_mesh(cells, cellSize)
    >>> pytta.fem2d.assemble(nodes, triangles)
    >>> pytta.fem2d.boundary_mass(nodes, edges)
    >>> pytta.fem2d.modes(nodes, triangles, numModes)
    >>> pytta.fem2d.harmonic(nodes, triangles, frequency, source)
    >>> pytta.fem2d.FEMPanel()
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .edu._demo import Demo


__all__ = ['rectangle_mesh', 'grid_mesh', 'assemble', 'boundary_mass',
           'modes', 'harmonic', 'FEMPanel']

RHO0, C0 = 1.21, 343.


def grid_mesh(cells, cellSize):
    """
    Mesh of a plan drawn in square cells.

    Parameters (default), (type):
    ------------------------------

        * cells (), (ndarray of bool):
            (nx, ny): True where there is air. False cells are walls,
            columns, or the outside;

        * cellSize (), (float):
            side of a cell, in metres;

    Return (type):
    --------------

        * nodes (ndarray):
            (nodes, 2), coordinates of the corners of the cells of air,
            in metres;

        * triangles (ndarray):
            (triangles, 3), the nodes of each triangle, two for each
            cell, with the diagonal alternating from cell to cell;

        * edges (ndarray):
            (edges, 2), the nodes of each edge on the boundary of the
            air, which are the walls.
    """
    cells = np.asarray(cells, dtype=bool)
    nx, ny = cells.shape
    number = -np.ones((nx + 1, ny + 1), dtype=int)
    triangles = []
    count = 0
    for i in range(nx):
        for j in range(ny):
            if not cells[i, j]:
                continue
            corners = []
            for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                if number[a, b] < 0:
                    number[a, b] = count
                    count += 1
                corners.append(number[a, b])
            if (i + j) % 2:
                triangles += [(corners[0], corners[1], corners[2]),
                              (corners[0], corners[2], corners[3])]
            else:
                triangles += [(corners[0], corners[1], corners[3]),
                              (corners[1], corners[2], corners[3])]
    nodes = np.zeros((count, 2))
    used = number >= 0
    ix, iy = np.nonzero(used)
    nodes[number[used]] = np.column_stack([ix, iy]) * cellSize
    triangles = np.array(triangles, dtype=int)
    # An edge that belongs to one triangle only is on the boundary.
    sides = np.sort(np.concatenate([triangles[:, [0, 1]],
                                    triangles[:, [1, 2]],
                                    triangles[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(sides, axis=0, return_counts=True)
    return nodes, triangles, unique[counts == 1]


def rectangle_mesh(Lx, Ly, nx, ny):
    """Mesh of a rectangle of Lx by Ly metres with nx by ny cells: the
    nodes, the triangles and the boundary edges, as in `grid_mesh`.
    The cells are Lx / nx by Ly / ny."""
    nodes, triangles, edges = grid_mesh(np.ones((nx, ny), dtype=bool), 1.)
    return nodes * np.array([Lx / nx, Ly / ny]), triangles, edges


def assemble(nodes, triangles):
    """
    Stiffness and mass matrices of the air.

    Return (type):
    --------------

        * K (sparse matrix), M (sparse matrix):
            (nodes, nodes): the integrals of grad N_i . grad N_j and of
            N_i N_j over the triangles, for the linear shape functions
            N_i.
    """
    nodes = np.asarray(nodes, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    x, y = nodes[triangles, 0], nodes[triangles, 1]
    # Gradients of the three shape functions of each triangle.
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]],
                 axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]],
                 axis=1)
    area = 0.5 * np.abs(b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    stiffness = (b[:, :, None] * b[:, None, :] + c[:, :, None]
                 * c[:, None, :]) / (4 * area[:, None, None])
    mass = area[:, None, None] / 12. * (np.ones((3, 3)) + np.eye(3))
    rows = np.repeat(triangles, 3, axis=1).ravel()
    columns = np.tile(triangles, (1, 3)).ravel()
    shape = (nodes.shape[0], nodes.shape[0])
    return (sp.csr_matrix((stiffness.ravel(), (rows, columns)), shape=shape),
            sp.csr_matrix((mass.ravel(), (rows, columns)), shape=shape))


def boundary_mass(nodes, edges):
    """
    Mass matrix of the boundary edges given, the integral of N_i N_j
    along them, which carries the absorption of the walls.
    """
    nodes = np.asarray(nodes, dtype=float)
    edges = np.asarray(edges, dtype=int)
    length = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)
    local = length[:, None, None] / 6. * (np.ones((2, 2)) + np.eye(2))
    rows = np.repeat(edges, 2, axis=1).ravel()
    columns = np.tile(edges, (1, 2)).ravel()
    return sp.csr_matrix((local.ravel(), (rows, columns)),
                         shape=(nodes.shape[0], nodes.shape[0]))


def modes(nodes, triangles, numModes=10, speedOfSound=C0):
    """
    Modes of a room with rigid walls.

    Parameters (default), (type):
    ------------------------------

        * nodes, triangles:
            the mesh, as from `grid_mesh`;

        * numModes (10), (int):
            number of modes, from the lowest, without the uniform
            pressure at 0 Hz;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * frequencies (ndarray):
            natural frequencies, in Hz, rising;

        * shapes (ndarray):
            (modes, nodes), the pressure of each mode at the nodes,
            scaled to a largest magnitude of 1.
    """
    K, M = assemble(nodes, triangles)
    # A small negative shift: K alone is singular, because a uniform
    # pressure costs no energy.
    values, vectors = spl.eigsh(K, k=numModes + 1, M=M, sigma=-1e-3,
                                which='LM')
    order = np.argsort(values)[1:]
    shapes = vectors[:, order].T
    shapes = shapes / shapes[np.arange(shapes.shape[0]),
                             np.argmax(np.abs(shapes), axis=1)][:, None]
    return speedOfSound * np.sqrt(np.maximum(values[order], 0.)) \
        / (2 * np.pi), shapes


def harmonic(nodes, triangles, frequency, source, edges=None, admittance=0.,
             damping=0., speedOfSound=C0):
    """
    Pressure field of a point source at one frequency.

    Parameters (default), (type):
    ------------------------------

        * nodes, triangles:
            the mesh;

        * frequency (), (float):
            frequency, in Hz;

        * source (), (tuple | int):
            position of the source, (x, y) in metres, taken to the
            closest node, or the number of a node;

        * edges (None), (ndarray):
            boundary edges that absorb, e.g. all those of `grid_mesh`;

        * admittance (0.), (float):
            their normalized admittance, rho0 c0 / Z: 0 rigid, 1 for
            the impedance of air;

        * damping (0.), (float):
            loss factor of the air itself, which gives every mode a
            width when the walls are rigid, e.g. 0.01;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * pressure (ndarray):
            complex pressure at every node, in pascals, for a line
            source of unit volume velocity per unit length. At a mode
            of a room without any loss the system has no solution, and
            the values are very large.
    """
    nodes = np.asarray(nodes, dtype=float)
    K, M = assemble(nodes, triangles)
    k = 2 * np.pi * frequency / speedOfSound
    system = (K - k**2 * (1 - 1j * damping) * M).astype(complex)
    if edges is not None and admittance:
        system = system + 1j * k * admittance * boundary_mass(nodes, edges)
    if np.ndim(source) == 0:
        node = int(source)
    else:
        node = int(np.argmin(np.linalg.norm(nodes - np.asarray(source),
                                            axis=1)))
    load = np.zeros(nodes.shape[0], dtype=complex)
    load[node] = 2j * np.pi * frequency * RHO0
    return spl.spsolve(sp.csc_matrix(system), load)


def _plans(Lx, Ly, cellSize):
    # The rooms of the panel, as cells of air.
    nx, ny = int(round(Lx / cellSize)), int(round(Ly / cellSize))
    full = np.ones((nx, ny), dtype=bool)
    L = full.copy()
    L[nx // 2:, ny // 2:] = False
    column = full.copy()
    column[int(0.4 * nx):int(0.6 * nx), int(0.35 * ny):int(0.65 * ny)] = False
    return {'rectangle': full, 'L shape': L, 'with a column': column}


class FEMPanel(Demo):
    """
    The plan of a room cut into triangles. In the view of the modes,
    the shape and the frequency of the mode chosen, with the list of
    the first ones; in the view of the response, the sound field of a
    source in a corner at the frequency chosen, with walls that absorb.
    The L-shaped room and the room with a column have modes that no
    formula gives.
    """

    title = 'Finite elements'
    figureSize = (10.5, 7)
    sliders = (('mode', 'Mode shown', 1., 12., 1., 1.),
               ('frequency', 'Frequency of the response [Hz]', 20., 200.,
                70., 1.),
               ('absorption', 'Admittance of the walls', 0., 1., 0.05,
                0.01),
               ('length', 'Length of the room [m]', 4., 10., 6., 0.2))
    choices = (('room', 'Room', ('rectangle', 'L shape', 'with a column')),
               ('view', 'View', ('mode', 'response')))
    width = 4.
    cellSize = 0.2

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def mesh(self):
        """The mesh of the room of the panel."""
        plan = _plans(self.values['length'], self.width,
                      self.cellSize)[self.values['room']]
        return grid_mesh(plan, self.cellSize)

    def draw(self):
        import matplotlib.tri as mtri
        nodes, triangles, edges = self.mesh()
        self.frequencies, shapes = modes(nodes, triangles, 12)
        axes = self.axes
        axes.clear()
        triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1],
                                           triangles)
        if self.values['view'] == 'mode':
            index = int(self.values['mode']) - 1
            self.field = shapes[index]
            axes.tripcolor(triangulation, self.field, shading='gouraud',
                           cmap='RdBu_r', vmin=-1, vmax=1)
            axes.set_title('Mode %d: %.1f Hz.   First modes: %s Hz' % (
                index + 1, self.frequencies[index],
                ', '.join('%.0f' % f for f in self.frequencies[:8])),
                fontsize=9)
        else:
            pressure = harmonic(nodes, triangles, self.values['frequency'],
                                (0., 0.), edges, self.values['absorption'],
                                damping=0.005)
            with np.errstate(divide='ignore'):
                self.field = 20 * np.log10(np.abs(pressure) / 2e-5)
            top = np.max(self.field)
            axes.tripcolor(triangulation, self.field, shading='gouraud',
                           cmap='magma', vmin=top - 50, vmax=top)
            closest = self.frequencies[np.argmin(np.abs(
                self.frequencies - self.values['frequency']))]
            axes.set_title('Response at %.0f Hz, source in the corner; '
                           'closest mode at %.1f Hz'
                           % (self.values['frequency'], closest), fontsize=9)
            axes.plot(0.05, 0.05, '*', color='C2', markersize=12)
        for edge in edges:
            axes.plot(nodes[edge, 0], nodes[edge, 1], color='#4a148c',
                      linewidth=1.5)
        axes.set_aspect('equal')
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
