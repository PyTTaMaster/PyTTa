# -*- coding: utf-8 -*-
"""
Reverberation time of a room at the design stage: Sabine, Eyring and
Arau-Puchades, with a table of materials.

Three formulas give the reverberation time from the volume V, the surface
S and the absorption of the room, and they differ in what they assume:

    * Sabine: T = 0.161 V / (A + 4 m V), with A the sum of the area of
      each surface times its absorption coefficient. It is right for
      rooms with little absorption, and gives a time above zero even for
      a room that absorbs everything;
    * Eyring: T = 0.161 V / (-S ln(1 - a) + 4 m V), with a the mean
      absorption coefficient. It goes to zero as a goes to 1;
    * Arau-Puchades: the product of the Eyring times of the three pairs
      of facing surfaces, each raised to the share of its area in the
      total. It is for rooms whose absorption is not evenly spread, as
      a classroom with an absorbing ceiling and hard walls, where the
      sound that travels between the hard walls decays more slowly than
      Eyring predicts.

The table of materials is Table 10.3 of Hansen, "Engineering noise
control" (in Goelzer, Hansen and Sehrndt, 2001), which collects Sabine
absorption coefficients from the published literature and from
manufacturers. They are examples: a design needs the coefficients of the
product that will be installed. The formulas were read in Passero and
Zannin (2010).

References:

    * C. H. Hansen, "Engineering noise control", in B. Goelzer, C. H.
      Hansen, G. A. Sehrndt (eds.), "Occupational exposure to noise:
      evaluation, prevention and control", WHO, 2001.
    * C. R. M. Passero, P. H. T. Zannin, "Statistical comparison of
      reverberation times measured by the integrated impulse response
      and interrupted noise methods, computationally simulated with ODEON
      software, and calculated by Sabine, Eyring and Arau-Puchades'
      formulas", Applied Acoustics 71, 1204-1210, 2010.

Available functions and windows:

    >>> pytta.edu.roomdesign.BANDS, pytta.edu.roomdesign.MATERIALS
    >>> pytta.edu.roomdesign.sabine(volume, areas, alphas)
    >>> pytta.edu.roomdesign.eyring(volume, areas, alphas)
    >>> pytta.edu.roomdesign.arau(dimensions, alphas)
    >>> pytta.edu.roomdesign.shoebox(dimensions, floor, ceiling, walls)
    >>> pytta.edu.roomdesign.RoomDesigner()
"""

import numpy as np

from ._demo import Demo


__all__ = ['BANDS', 'MATERIALS', 'sabine', 'eyring', 'arau', 'shoebox',
           'RoomDesigner']

#: Octave bands of the absorption coefficients, in Hz.
BANDS = np.array([125., 250., 500., 1000., 2000., 4000.])

#: Sabine absorption coefficients of building materials in the bands of
#: `BANDS` (Hansen, 2001, Table 10.3).
MATERIALS = {
    'brick, unglazed': (0.03, 0.03, 0.03, 0.04, 0.05, 0.07),
    'brick, unglazed, painted': (0.01, 0.01, 0.02, 0.02, 0.02, 0.03),
    'carpet on foam rubber': (0.08, 0.23, 0.57, 0.69, 0.71, 0.73),
    'carpet on concrete': (0.02, 0.06, 0.14, 0.37, 0.60, 0.65),
    'concrete block, coarse': (0.36, 0.44, 0.31, 0.29, 0.39, 0.25),
    'concrete block, painted': (0.10, 0.05, 0.06, 0.07, 0.09, 0.08),
    'concrete or terrazzo floor': (0.01, 0.01, 0.015, 0.02, 0.02, 0.02),
    'resilient flooring on concrete': (0.02, 0.03, 0.03, 0.03, 0.03, 0.02),
    'hardwood floor': (0.15, 0.11, 0.10, 0.07, 0.06, 0.07),
    'glass, heavy plate': (0.18, 0.06, 0.04, 0.03, 0.02, 0.02),
    'glass, standard window': (0.35, 0.25, 0.18, 0.12, 0.07, 0.04),
    'gypsum board, 1/2 in.': (0.29, 0.10, 0.05, 0.04, 0.07, 0.09),
    'fibreglass panels, 1.5 in.': (0.86, 0.91, 0.80, 0.89, 0.62, 0.47),
    'plywood panels, 3/8 in.': (0.28, 0.22, 0.17, 0.09, 0.10, 0.11),
    'plaster, rough, on lath': (0.02, 0.03, 0.04, 0.05, 0.04, 0.03),
    'plaster, smooth, on lath': (0.02, 0.02, 0.03, 0.04, 0.04, 0.03),
    'polyurethane foam, 1 in.': (0.16, 0.25, 0.45, 0.84, 0.97, 0.87),
    'mineral fibre ceiling tile': (0.18, 0.45, 0.81, 0.97, 0.93, 0.82),
    'marble or glazed tile': (0.01, 0.01, 0.01, 0.01, 0.02, 0.02),
    'solid wood, 2 in.': (0.01, 0.05, 0.05, 0.04, 0.04, 0.04),
}


def _alpha(material):
    if isinstance(material, str):
        if material not in MATERIALS:
            raise ValueError("Unknown material %r. The table has: %s"
                             % (material, ', '.join(sorted(MATERIALS))))
        return np.array(MATERIALS[material])
    return np.asarray(material, dtype=float)


def _surfaces(areas, alphas):
    areas = np.asarray(areas, dtype=float)
    alphas = np.array([_alpha(a) for a in alphas], dtype=float)
    if areas.ndim != 1 or alphas.shape[0] != areas.size:
        raise ValueError("One absorption is needed for each area.")
    return areas, alphas


def sabine(volume, areas, alphas, airAbsorption=0.):
    """
    Reverberation time by Sabine's formula, T = 0.161 V / (A + 4 m V).

    Parameters (default), (type):
    ------------------------------

        * volume (), (float):
            volume of the room, in m3;

        * areas (), (array-like):
            area of each surface, in m2;

        * alphas (), (sequence):
            absorption of each surface: a name of `MATERIALS`, or the
            coefficients by band;

        * airAbsorption (0.), (float | array-like):
            energy attenuation coefficient m of the air, in 1/m, by
            band. It matters in large rooms and at high frequencies;

    Return (type):
    --------------

        * T (ndarray):
            reverberation time of each band, in seconds.
    """
    areas, alphas = _surfaces(areas, alphas)
    absorption = areas @ alphas
    return 0.161 * volume / (absorption
                             + 4 * np.asarray(airAbsorption) * volume)


def eyring(volume, areas, alphas, airAbsorption=0.):
    """
    Reverberation time by Eyring's formula,
    T = 0.161 V / (-S ln(1 - a) + 4 m V), with the mean absorption
    coefficient a of the surfaces. The arguments are those of `sabine`.
    A coefficient of 1 or more in the mean gives zero.
    """
    areas, alphas = _surfaces(areas, alphas)
    total = np.sum(areas)
    mean = np.minimum(areas @ alphas / total, 1.)
    with np.errstate(divide='ignore'):
        absorption = -total * np.log(1 - mean)
    return 0.161 * volume / (absorption
                             + 4 * np.asarray(airAbsorption) * volume)


def arau(dimensions, alphas, airAbsorption=0.):
    """
    Reverberation time of a rectangular room by the formula of
    Arau-Puchades.

    T = product over x, y, z of
    [0.16 V / (-S ln(1 - a_i) + 4 m V)]^(S_i / S), where S_i is the area
    of the pair of surfaces that face each other along the axis i, and
    a_i their mean absorption coefficient.

    Parameters (default), (type):
    ------------------------------

        * dimensions (), (tuple):
            length, width and height of the room (Lx, Ly, Lz), in
            metres;

        * alphas (), (sequence):
            absorption of the six surfaces, in the order: the two walls
            across x, the two walls across y, the floor and the ceiling.
            Each one is a name of `MATERIALS` or the coefficients by
            band;

        * airAbsorption (0.), (float | array-like):
            energy attenuation coefficient m of the air, in 1/m;

    Return (type):
    --------------

        * T (ndarray):
            reverberation time of each band, in seconds.
    """
    lx, ly, lz = (float(d) for d in dimensions)
    if len(alphas) != 6:
        raise ValueError("Six surfaces are needed: two across x, two "
                         "across y, the floor and the ceiling.")
    volume = lx * ly * lz
    single = np.array([ly * lz, lx * lz, lx * ly])
    total = 2 * np.sum(single)
    alphas = [_alpha(a) for a in alphas]
    T = 1.
    for axis in range(3):
        mean = np.minimum((alphas[2 * axis] + alphas[2 * axis + 1]) / 2, 1.)
        with np.errstate(divide='ignore'):
            absorption = -total * np.log(1 - mean)
        partial = 0.16 * volume / (absorption
                                   + 4 * np.asarray(airAbsorption) * volume)
        T = T * partial**(2 * single[axis] / total)
    return T


def shoebox(dimensions, floor, ceiling, walls, airAbsorption=0.):
    """
    The three reverberation times of a rectangular room with one
    material on the floor, one on the ceiling and one on the four walls.

    Parameters (default), (type):
    ------------------------------

        * dimensions (), (tuple):
            length, width and height of the room, in metres;

        * floor, ceiling, walls (), (str | array-like):
            a name of `MATERIALS` or the coefficients by band;

        * airAbsorption (0.), (float | array-like):
            energy attenuation coefficient m of the air, in 1/m;

    Return (type):
    --------------

        * times (dict):
            'sabine', 'eyring' and 'arau', each an array with the
            reverberation time of the bands of `BANDS`, in seconds, and
            'volume' and 'surface'.
    """
    lx, ly, lz = (float(d) for d in dimensions)
    volume = lx * ly * lz
    areas = [ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly]
    alphas = [walls, walls, walls, walls, floor, ceiling]
    return {'sabine': sabine(volume, areas, alphas, airAbsorption),
            'eyring': eyring(volume, areas, alphas, airAbsorption),
            'arau': arau((lx, ly, lz), alphas, airAbsorption),
            'volume': volume, 'surface': float(np.sum(areas))}


class RoomDesigner(Demo):
    """
    A rectangular room with a material on each kind of surface: the
    reverberation time by band from the three formulas, against a
    target.

    Put an absorbing ceiling over hard walls and the formulas part:
    Arau-Puchades stays well above Eyring.
    """

    title = 'Reverberation time of a room'
    figureSize = (11, 7)
    sliders = (('length', 'Length [m]', 3., 30., 8., 0.5),
               ('width', 'Width [m]', 3., 20., 6., 0.5),
               ('height', 'Height [m]', 2.2, 10., 3., 0.1),
               ('target', 'Target at 500 Hz [s]', 0.2, 3., 0.6, 0.05))
    choices = (('floor', 'Floor', ('resilient flooring on concrete',
                                   'carpet on concrete',
                                   'hardwood floor')),
               ('ceiling', 'Ceiling', ('plaster, smooth, on lath',
                                       'gypsum board, 1/2 in.',
                                       'mineral fibre ceiling tile')),
               ('walls', 'Walls', ('brick, unglazed, painted',
                                   'gypsum board, 1/2 in.',
                                   'fibreglass panels, 1.5 in.')))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Octave band [Hz]')
        self.axes.set_ylabel('Reverberation time [s]')
        index = np.arange(BANDS.size)
        self._lines = {name: self.axes.plot(index, 0 * index, marker=mark,
                                            label=label)[0]
                       for name, mark, label in (
                           ('sabine', 'o', 'Sabine'),
                           ('eyring', 's', 'Eyring'),
                           ('arau', '^', 'Arau-Puchades'))}
        self._target = self.axes.axhspan(0, 0, color='tab:green', alpha=0.2,
                                         label='target, within 20 %')
        self.axes.set_xticks(index)
        self.axes.set_xticklabels(['%g' % f for f in BANDS])
        self.axes.legend(fontsize=8, loc='upper right')

    def times(self):
        """The dict of `shoebox` for the room of the window."""
        return shoebox((self.values['length'], self.values['width'],
                        self.values['height']), self.values['floor'],
                       self.values['ceiling'], self.values['walls'])

    def draw(self):
        times = self.times()
        for name, line in self._lines.items():
            line.set_ydata(times[name])
        target = self.values['target']
        self._target.set_y(0.8 * target)
        self._target.set_height(0.4 * target)
        highest = max(np.max(times['sabine']), np.max(times['arau']),
                      1.2 * target)
        self.axes.set_ylim(0, 1.1 * highest)
        self.axes.set_title('volume %.0f m3, surface %.0f m2'
                            % (times['volume'], times['surface']),
                            fontsize=9)
