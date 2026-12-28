# -*- coding: utf-8 -*-
"""
A library of finite elements for acoustics, in two and three dimensions.

A finite element mesh cuts the air into pieces of a simple shape, and
inside each piece the sound pressure is interpolated from its values at
the nodes of the piece. The shape of the piece and the number of its
nodes are the type of the element:

    two dimensions
        'tri3'    triangle, 3 nodes, linear
        'tri6'    triangle, 6 nodes, quadratic
        'quad4'   quadrilateral, 4 nodes, bilinear
        'quad8'   quadrilateral, 8 nodes, quadratic (serendipity)
        'quad9'   quadrilateral, 9 nodes, biquadratic

    three dimensions
        'tet4'    tetrahedron, 4 nodes, linear
        'tet10'   tetrahedron, 10 nodes, quadratic
        'hex8'    hexahedron, 8 nodes, trilinear
        'hex20'   hexahedron, 20 nodes, quadratic (serendipity)
        'hex27'   hexahedron, 27 nodes, triquadratic
        'wedge6'  prism with triangular base, 6 nodes

    boundaries
        'line2', 'line3'  edges of the elements in two dimensions; the
        faces of the elements in three dimensions are the elements of
        two dimensions above.

Linear elements are simple and need many nodes: the error of a natural
frequency falls with the square of the element size. With quadratic
elements it falls with the fourth power, so the same accuracy takes far
fewer nodes, and their curved sides follow a curved wall. Triangles and
tetrahedra fill any shape; quadrilaterals and hexahedra are more
accurate for the same number of nodes where the shape allows them.

The shape functions are not written out one by one. Each type is
defined by its nodes on the reference element and by the monomials that
its interpolation holds, and the shape functions are the combinations
of those monomials that are 1 at one node and 0 at the others. The
element matrices are integrated numerically on the reference element
(isoparametric elements), so elements with straight or curved sides and
of any proportion are handled alike.

    * `shape` evaluates the shape functions of a type;
    * `assemble` builds the stiffness and mass matrices of the air for a
      mesh of one type, and `boundary_mass` the mass matrix of walls
      that absorb;
    * `boundary` finds the faces of a mesh that lie on its boundary;
    * `rectangle` and `box` make meshes of any of the types, to try
      them;
    * `modes` solves for the natural frequencies and shapes.

The formulation is the standard isoparametric one (Zienkiewicz, Taylor
and Zhu, "The finite element method"; Hughes, "The finite element
method"), written from memory. Every type is checked by the tests
against exact integrals and against the modes of a rectangle or a box.

Available functions and windows:

    >>> pytta.elements.KINDS
    >>> pytta.elements.shape(kind, points)
    >>> pytta.elements.assemble(nodes, cells, kind)
    >>> pytta.elements.boundary(cells, kind)
    >>> pytta.elements.boundary_mass(nodes, faces, kind)
    >>> pytta.elements.rectangle(Lx, Ly, nx, ny, kind)
    >>> pytta.elements.box(Lx, Ly, Lz, nx, ny, nz, kind)
    >>> pytta.elements.modes(K, M, numModes)
    >>> pytta.elements.ElementsPanel()
    >>> pytta.elements.SolidElementsPanel()
"""

import itertools

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from matplotlib.ticker import NullFormatter

from .edu._demo import Demo


__all__ = ['KINDS', 'shape', 'assemble', 'boundary', 'boundary_mass',
           'rectangle', 'box', 'modes', 'ElementsPanel',
           'SolidElementsPanel']

C0 = 343.


def _lattice(steps, dim):
    # Points of a regular lattice on [0, 1]^dim, the first coordinate
    # running fastest.
    axis = np.linspace(0., 1., steps)
    grids = np.meshgrid(*([axis] * dim), indexing='ij')
    return np.column_stack([grid.T.ravel() for grid in grids])


def _powers(limit, dim, total=None):
    # Exponents of the monomials with each exponent up to `limit` and,
    # when given, a total degree up to `total`.
    return np.array([exponents for exponents
                     in itertools.product(range(limit + 1), repeat=dim)
                     if total is None or sum(exponents) <= total])


def _simplex(dim, order):
    # Nodes of a simplex: its vertices and, for the second order, the
    # middle of each edge.
    vertices = np.vstack([np.zeros(dim), np.eye(dim)])
    if order == 1:
        return vertices
    middles = [0.5 * (vertices[a] + vertices[b])
               for a, b in itertools.combinations(range(dim + 1), 2)]
    return np.vstack([vertices, middles])


def _serendipity(dim):
    # Nodes and monomials of the quadratic element without nodes inside
    # its faces and its volume: those of the full quadratic element with
    # at most one coordinate at a middle.
    nodes = _lattice(3, dim)
    keep = np.sum(np.isclose(nodes, 0.5), axis=1) <= 1
    powers = np.array([p for p in _powers(2, dim)
                       if np.sum(p == 2) <= 1 and (np.sum(p) <= 2 or
                                                   np.sum(p == 2) == 1
                                                   or dim == 3)])
    if dim == 3:
        # 1, the linear and bilinear terms, xyz, and one square times
        # the terms that do not hold its variable twice: 20 in all.
        powers = np.array([p for p in _powers(2, 3)
                           if np.sum(p == 2) <= 1
                           and not (np.sum(p == 2) == 1
                                    and np.sum(p) > 4)])
    return nodes[keep], powers


def _define():
    kinds = {}

    def add(name, dim, family, nodes, powers):
        vandermonde = np.prod(nodes[:, None, :]**powers[None, :, :], axis=2)
        kinds[name] = {'dim': dim, 'family': family, 'nodes': nodes,
                       'powers': powers,
                       'coefficients': np.linalg.inv(vandermonde)}

    add('line2', 1, 'box', _lattice(2, 1), _powers(1, 1))
    add('line3', 1, 'box', _lattice(3, 1), _powers(2, 1))
    add('tri3', 2, 'simplex', _simplex(2, 1), _powers(1, 2, 1))
    add('tri6', 2, 'simplex', _simplex(2, 2), _powers(2, 2, 2))
    add('quad4', 2, 'box', _lattice(2, 2), _powers(1, 2))
    add('quad8', 2, 'box', *_serendipity(2))
    add('quad9', 2, 'box', _lattice(3, 2), _powers(2, 2))
    add('tet4', 3, 'simplex', _simplex(3, 1), _powers(1, 3, 1))
    add('tet10', 3, 'simplex', _simplex(3, 2), _powers(2, 3, 2))
    add('hex8', 3, 'box', _lattice(2, 3), _powers(1, 3))
    add('hex20', 3, 'box', *_serendipity(3))
    add('hex27', 3, 'box', _lattice(3, 3), _powers(2, 3))
    # A triangle in x and y, straight along z.
    triangle = _simplex(2, 1)
    add('wedge6', 3, 'wedge',
        np.vstack([np.column_stack([triangle, np.full(3, z)])
                   for z in (0., 1.)]),
        np.array([list(p) + [q] for q in (0, 1) for p in _powers(1, 2, 1)]))
    return kinds


#: The element types: for each, its dimension, its nodes on the
#: reference element and the monomials of its interpolation.
KINDS = _define()


def shape(kind, points):
    """
    Shape functions of an element type at points of its reference
    element.

    Parameters (default), (type):
    ------------------------------

        * kind (), (str):
            one of `KINDS`;

        * points (), (array-like):
            (points, dimension), in the coordinates of the reference
            element: the unit square or cube for quadrilaterals and
            hexahedra, the simplex with a corner at the origin and
            sides of 1 for triangles and tetrahedra;

    Return (type):
    --------------

        * N (ndarray):
            (points, nodes), the value of each shape function;

        * dN (ndarray):
            (points, nodes, dimension), its derivatives along the
            reference coordinates.
    """
    if kind not in KINDS:
        raise ValueError("'kind' is one of %s." % sorted(KINDS))
    element = KINDS[kind]
    points = np.atleast_2d(np.asarray(points, dtype=float))
    powers, coefficients = element['powers'], element['coefficients']
    monomials = np.prod(points[:, None, :]**powers[None, :, :], axis=2)
    N = monomials @ coefficients
    dN = np.empty((points.shape[0], N.shape[1], element['dim']))
    for axis in range(element['dim']):
        lowered = powers.copy()
        lowered[:, axis] = np.maximum(lowered[:, axis] - 1, 0)
        derivative = powers[:, axis] * np.prod(
            points[:, None, :]**lowered[None, :, :], axis=2)
        dN[:, :, axis] = derivative @ coefficients
    return N, dN


def _gauss(count):
    points, weights = np.polynomial.legendre.leggauss(count)
    return 0.5 * (points + 1), 0.5 * weights


def _quadrature(kind):
    # Points and weights that integrate the element matrices exactly on
    # the reference element with straight sides.
    element = KINDS[kind]
    dim, family = element['dim'], element['family']
    count = 2 if np.max(element['powers']) == 1 else 3
    x, w = _gauss(count + 1)
    if family == 'box':
        grids = np.meshgrid(*([x] * dim), indexing='ij')
        weights = np.meshgrid(*([w] * dim), indexing='ij')
        return (np.column_stack([grid.ravel() for grid in grids]),
                np.prod([weight.ravel() for weight in weights], axis=0))
    if family == 'simplex' and dim == 2:
        # The square folded onto the triangle.
        u, v = [grid.ravel() for grid in np.meshgrid(x, x, indexing='ij')]
        wu, wv = [grid.ravel() for grid in np.meshgrid(w, w, indexing='ij')]
        return np.column_stack([u, v * (1 - u)]), wu * wv * (1 - u)
    if family == 'simplex':
        u, v, t = [grid.ravel() for grid
                   in np.meshgrid(x, x, x, indexing='ij')]
        wu, wv, wt = [grid.ravel() for grid
                      in np.meshgrid(w, w, w, indexing='ij')]
        return (np.column_stack([u, v * (1 - u), t * (1 - u) * (1 - v)]),
                wu * wv * wt * (1 - u)**2 * (1 - v))
    u, v, t = [grid.ravel() for grid in np.meshgrid(x, x, x, indexing='ij')]
    wu, wv, wt = [grid.ravel() for grid
                  in np.meshgrid(w, w, w, indexing='ij')]
    return np.column_stack([u, v * (1 - u), t]), wu * wv * wt * (1 - u)


def _scatter(local, cells, numNodes):
    count = cells.shape[1]
    rows = np.repeat(cells, count, axis=1).ravel()
    columns = np.tile(cells, (1, count)).ravel()
    return sp.csr_matrix((local.ravel(), (rows, columns)),
                         shape=(numNodes, numNodes))


def assemble(nodes, cells, kind):
    """
    Stiffness and mass matrices of the air for a mesh of one element
    type.

    Parameters (default), (type):
    ------------------------------

        * nodes (), (array-like):
            (nodes, dimension), coordinates in metres;

        * cells (), (array-like):
            (elements, nodes of the type), the nodes of each element,
            in the order of the nodes of the type in `KINDS`;

        * kind (), (str):
            element type. For a mesh of several types, add the
            matrices of each;

    Return (type):
    --------------

        * K (sparse matrix), M (sparse matrix):
            the integrals of grad N_i . grad N_j and of N_i N_j over
            the elements.
    """
    nodes = np.asarray(nodes, dtype=float)
    cells = np.asarray(cells, dtype=int)
    points, weights = _quadrature(kind)
    N, dN = shape(kind, points)
    if nodes.shape[1] != KINDS[kind]['dim']:
        raise ValueError("The nodes have %d coordinates and '%s' has %d."
                         % (nodes.shape[1], kind, KINDS[kind]['dim']))
    X = nodes[cells]
    # Jacobian of the map from the reference element, at each point.
    J = np.einsum('ena,qnb->eqab', X, dN)
    determinant = np.abs(np.linalg.det(J))
    gradient = np.einsum('qnb,eqba->eqna', dN, np.linalg.inv(J))
    scale = weights[None, :] * determinant
    stiffness = np.einsum('eq,eqna,eqma->enm', scale, gradient, gradient)
    mass = np.einsum('eq,qn,qm->enm', scale, N, N)
    return (_scatter(stiffness, cells, nodes.shape[0]),
            _scatter(mass, cells, nodes.shape[0]))


def _faces(kind):
    # The faces of the reference element: for each, its type and its
    # local nodes in the order of that type.
    element = KINDS[kind]
    nodes, dim, family = element['nodes'], element['dim'], element['family']
    planes = []
    for axis in range(dim):
        others = [a for a in range(dim) if a != axis]
        planes.append((np.isclose(nodes[:, axis], 0.), others))
        if family == 'box' or (family == 'wedge' and axis == 2):
            planes.append((np.isclose(nodes[:, axis], 1.), others))
    if family == 'simplex':
        planes.append((np.isclose(np.sum(nodes, axis=1), 1.),
                       list(range(1, dim))))
    elif family == 'wedge':
        planes.append((np.isclose(nodes[:, 0] + nodes[:, 1], 1.), [1, 2]))
    names = {1: {2: 'line2', 3: 'line3'},
             2: {3: 'tri3', 6: 'tri6', 4: 'quad4', 8: 'quad8', 9: 'quad9'}}
    result = []
    for mask, others in planes:
        local = np.flatnonzero(mask)
        faceKind = names[dim - 1][local.size]
        wanted = KINDS[faceKind]['nodes']
        coordinates = nodes[local][:, others]
        order = [int(local[np.argmin(np.linalg.norm(coordinates - point,
                                                    axis=1))])
                 for point in wanted]
        result.append((faceKind, order))
    return result


def boundary(cells, kind):
    """
    Faces of a mesh that lie on its boundary: those that belong to one
    element only.

    Return (type):
    --------------

        * faces (dict):
            for each face type found, e.g. 'line2' or 'quad8', an array
            (faces, nodes of the type) with the nodes of each face, in
            the order of that type.
    """
    cells = np.asarray(cells, dtype=int)
    collected = {}
    for faceKind, local in _faces(kind):
        collected.setdefault(faceKind, []).append(cells[:, local])
    result = {}
    everything = [(faceKind, face) for faceKind, groups in collected.items()
                  for group in groups for face in group]
    keys = {}
    for faceKind, face in everything:
        keys.setdefault(tuple(sorted(face)), []).append((faceKind, face))
    for found in keys.values():
        if len(found) == 1:
            result.setdefault(found[0][0], []).append(found[0][1])
    return {faceKind: np.array(faces) for faceKind, faces in result.items()}


def boundary_mass(nodes, faces, kind):
    """
    Mass matrix of boundary faces of one type, the integral of N_i N_j
    over them, which carries the absorption of the walls:
    (K - k^2 M + j k beta M_b) p = sources.

    Parameters (default), (type):
    ------------------------------

        * nodes (), (array-like):
            coordinates of the nodes of the mesh;

        * faces (), (array-like):
            (faces, nodes of the type), e.g. one entry of `boundary`;

        * kind (), (str):
            type of the faces: 'line2' or 'line3' in two dimensions,
            a triangle or a quadrilateral in three.
    """
    nodes = np.asarray(nodes, dtype=float)
    faces = np.asarray(faces, dtype=int)
    points, weights = _quadrature(kind)
    N, dN = shape(kind, points)
    tangents = np.einsum('ena,qnb->eqab', nodes[faces], dN)
    if KINDS[kind]['dim'] == 1:
        measure = np.linalg.norm(tangents[..., 0], axis=2)
    else:
        measure = np.linalg.norm(np.cross(tangents[..., 0],
                                          tangents[..., 1]), axis=2)
    mass = np.einsum('eq,qn,qm->enm', weights[None, :] * measure, N, N)
    return _scatter(mass, faces, nodes.shape[0])


def _mesh(divisions, lengths, kind):
    # A mesh of a rectangle or a box. The nodes are taken from a
    # lattice with half steps, so that the middle nodes of quadratic
    # elements are shared between neighbours.
    element = KINDS[kind]
    dim, family = element['dim'], element['family']
    if family == 'box':
        pieces = [np.rint(2 * element['nodes']).astype(int)]
    else:
        base = 2 if family == 'wedge' else dim
        quadratic = np.max(element['powers']) == 2 and family == 'simplex'
        pieces = []
        for permutation in itertools.permutations(range(base)):
            # One simplex of the split of the unit cell along the path
            # of the permutation.
            vertices = [np.zeros(base, dtype=int)]
            for axis in permutation:
                step = vertices[-1].copy()
                step[axis] = 1
                vertices.append(step)
            vertices = np.array(vertices)
            offsets = [2 * vertex for vertex in vertices]
            if quadratic:
                offsets += [vertices[a] + vertices[b] for a, b
                            in itertools.combinations(range(base + 1), 2)]
            offsets = np.array(offsets)
            if family == 'wedge':
                offsets = np.vstack([np.column_stack(
                    [offsets, np.full(offsets.shape[0], z)]) for z in (0, 2)])
            pieces.append(offsets)
    numbers, coordinates, cells = {}, [], []
    for index in itertools.product(*[range(n) for n in divisions]):
        origin = 2 * np.array(index)
        for offsets in pieces:
            cell = []
            for point in origin + offsets:
                key = tuple(point)
                if key not in numbers:
                    numbers[key] = len(coordinates)
                    coordinates.append(point / (2. * np.array(divisions))
                                       * np.array(lengths))
                cell.append(numbers[key])
            cells.append(cell)
    return np.array(coordinates), np.array(cells)


def rectangle(Lx, Ly, nx, ny, kind='quad4'):
    """
    Mesh of a rectangle with elements of a type of two dimensions.

    Parameters (default), (type):
    ------------------------------

        * Lx, Ly (), (float):
            sides, in metres;

        * nx, ny (), (int):
            number of cells along each side. A cell is one
            quadrilateral or two triangles;

        * kind ('quad4'), (str):
            'tri3', 'tri6', 'quad4', 'quad8' or 'quad9';

    Return (type):
    --------------

        * nodes (ndarray), cells (ndarray):
            the coordinates of the nodes and the nodes of each element.
    """
    if kind not in KINDS or KINDS[kind]['dim'] != 2:
        raise ValueError("'kind' is an element of two dimensions.")
    return _mesh((nx, ny), (Lx, Ly), kind)


def box(Lx, Ly, Lz, nx, ny, nz, kind='hex8'):
    """
    Mesh of a box with elements of a type of three dimensions: 'tet4',
    'tet10', 'hex8', 'hex20', 'hex27' or 'wedge6'. A cell is one
    hexahedron, six tetrahedra or two prisms. It returns the nodes and
    the cells, as `rectangle`.
    """
    if kind not in KINDS or KINDS[kind]['dim'] != 3:
        raise ValueError("'kind' is an element of three dimensions.")
    return _mesh((nx, ny, nz), (Lx, Ly, Lz), kind)


def modes(K, M, numModes=10, speedOfSound=C0):
    """
    Natural frequencies and mode shapes of a room with rigid walls,
    from its matrices.

    Return (type):
    --------------

        * frequencies (ndarray):
            in Hz, rising, without the uniform pressure at 0 Hz;

        * shapes (ndarray):
            (modes, nodes), each scaled to a largest magnitude of 1.
    """
    values, vectors = spl.eigsh(K, k=numModes + 1, M=M, sigma=-1e-3,
                                which='LM')
    order = np.argsort(values)[1:]
    shapes = vectors[:, order].T
    shapes = shapes / shapes[np.arange(shapes.shape[0]),
                             np.argmax(np.abs(shapes), axis=1)][:, None]
    return speedOfSound * np.sqrt(np.maximum(values[order], 0.)) \
        / (2 * np.pi), shapes


def _exact(lengths, count):
    orders = itertools.product(range(count + 2), repeat=len(lengths))
    values = sorted(C0 / 2 * np.sqrt(sum((n / L)**2 for n, L
                                         in zip(order, lengths)))
                    for order in orders if any(order))
    return np.array(values[:count])


_cache = {}


def _convergence(kind, lengths, sizes, mode):
    # Number of nodes and relative error of one natural frequency, for
    # several meshes of a type.
    result = []
    for size in sizes:
        key = (kind, lengths, size, mode)
        if key not in _cache:
            divisions = [max(int(round(size * L / max(lengths))), 1)
                         for L in lengths]
            nodes, cells = _mesh(divisions, lengths, kind)
            frequencies, _ = modes(*assemble(nodes, cells, kind), mode)
            exact = _exact(lengths, mode)[mode - 1]
            _cache[key] = (nodes.shape[0],
                           abs(frequencies[mode - 1] - exact) / exact)
        result.append(_cache[key])
    return np.array(result)


class ElementsPanel(Demo):
    """
    The element types of two dimensions on a room of 5 m by 3 m: the
    mesh with its nodes and one mode on it, and the error of that
    natural frequency against the number of nodes for every type.
    Quadratic elements reach with a few hundred nodes what linear ones
    do not reach with thousands.
    """

    title = 'Finite element types'
    figureSize = (10.5, 7)
    sliders = (('cells', 'Cells along the length', 2., 16., 6., 1.),
               ('mode', 'Mode', 1., 8., 4., 1.))
    choices = (('kind', 'Element', ('tri3', 'tri6', 'quad4', 'quad8',
                                    'quad9')),)
    lengths = (5., 3.)
    sizes = (4, 8, 16)

    def build(self, area):
        grid = area.subgridspec(1, 2, wspace=0.3)
        self.meshAxes = self.figure.add_subplot(grid[0])
        self.errorAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        import matplotlib.tri as mtri
        kind, mode = self.values['kind'], int(self.values['mode'])
        nx = int(self.values['cells'])
        ny = max(int(round(nx * self.lengths[1] / self.lengths[0])), 1)
        nodes, cells = rectangle(*self.lengths, nx, ny, kind)
        frequencies, shapes = modes(*assemble(nodes, cells, kind), mode)
        exact = _exact(self.lengths, mode)[mode - 1]
        self.numNodes = nodes.shape[0]
        self.frequency = float(frequencies[mode - 1])
        #: Relative error of the natural frequency shown.
        self.error = abs(self.frequency - exact) / exact
        axes = self.meshAxes
        axes.clear()
        axes.tripcolor(mtri.Triangulation(nodes[:, 0], nodes[:, 1]),
                       shapes[mode - 1], shading='gouraud', cmap='RdBu_r',
                       vmin=-1, vmax=1)
        # The sides of the elements, through their corner nodes.
        corners = 3 if kind.startswith('tri') else 4
        reference = KINDS[kind]['nodes']
        isCorner = np.all(np.isclose(reference, 0.) | np.isclose(reference,
                                                                 1.), axis=1)
        local = np.flatnonzero(isCorner)[:corners]
        if corners == 4:
            local = local[[0, 1, 3, 2]]
        for cell in cells:
            outline = nodes[cell[list(local) + [local[0]]]]
            axes.plot(outline[:, 0], outline[:, 1], color='#4a148c',
                      linewidth=0.6)
        axes.plot(nodes[:, 0], nodes[:, 1], '.', color='#4a148c',
                  markersize=3)
        axes.set_aspect('equal')
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
        axes.set_title('%s: %d nodes, %.2f Hz (exact %.2f), error %.3f %%'
                       % (kind, self.numNodes, self.frequency, exact,
                          100 * self.error), fontsize=9)
        axes = self.errorAxes
        axes.clear()
        for other in self.choices[0][2]:
            curve = _convergence(other, self.lengths, self.sizes, mode)
            axes.loglog(curve[:, 0], 100 * np.maximum(curve[:, 1], 1e-9),
                        'o-', markersize=3, label=other,
                        linewidth=2.5 if other == kind else 1.)
        axes.loglog(self.numNodes, 100 * max(self.error, 1e-9), 's',
                    color='C3', markersize=8)
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.set_xlabel('Nodes')
        axes.set_ylabel('Error of the frequency [%]')
        axes.legend(loc='lower left', fontsize=8)


class SolidElementsPanel(Demo):
    """
    The element types of three dimensions on a room of 5 m by 4 m by
    3 m: the nodes of the mesh coloured by one mode, and the error of
    that natural frequency against the number of nodes for every type.
    """

    title = 'Finite element types in 3D'
    figureSize = (10.5, 7)
    sliders = (('cells', 'Cells along the length', 1., 6., 3., 1.),
               ('mode', 'Mode', 1., 6., 2., 1.))
    choices = (('kind', 'Element', ('tet4', 'tet10', 'hex8', 'hex20',
                                    'hex27', 'wedge6')),)
    lengths = (5., 4., 3.)
    sizes = (2, 3, 5)

    def build(self, area):
        grid = area.subgridspec(1, 2, wspace=0.25)
        self.meshAxes = self.figure.add_subplot(grid[0], projection='3d')
        self.errorAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        kind, mode = self.values['kind'], int(self.values['mode'])
        size = int(self.values['cells'])
        divisions = [max(int(round(size * L / self.lengths[0])), 1)
                     for L in self.lengths]
        nodes, cells = box(*self.lengths, *divisions, kind)
        frequencies, shapes = modes(*assemble(nodes, cells, kind), mode)
        exact = _exact(self.lengths, mode)[mode - 1]
        self.numNodes = nodes.shape[0]
        self.frequency = float(frequencies[mode - 1])
        self.error = abs(self.frequency - exact) / exact
        axes = self.meshAxes
        axes.clear()
        axes.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                     c=shapes[mode - 1], cmap='RdBu_r', vmin=-1, vmax=1,
                     s=18, depthshade=False)
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
        axes.set_zlabel('z [m]')
        if self.theme == 'dark':
            # The walls of the 3D plot and its third label follow the
            # dark look, which the base class sets for flat plots only.
            for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
                axis.set_pane_color((0.11, 0.14, 0.18, 1.))
            axes.zaxis.label.set_color('#e8edf2')
            axes.tick_params(axis='z', colors='#8794a3')
        axes.set_title('%s: %d nodes, %.2f Hz (exact %.2f)'
                       % (kind, self.numNodes, self.frequency, exact),
                       fontsize=9)
        axes = self.errorAxes
        axes.clear()
        for other in self.choices[0][2]:
            curve = _convergence(other, self.lengths, self.sizes, mode)
            axes.loglog(curve[:, 0], 100 * np.maximum(curve[:, 1], 1e-9),
                        'o-', markersize=3, label=other,
                        linewidth=2.5 if other == kind else 1.)
        axes.loglog(self.numNodes, 100 * max(self.error, 1e-9), 's',
                    color='C3', markersize=8)
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.set_xlabel('Nodes')
        axes.set_ylabel('Error of the frequency [%]')
        axes.legend(loc='lower left', fontsize=8)
