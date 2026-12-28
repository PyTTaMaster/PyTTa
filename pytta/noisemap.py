# -*- coding: utf-8 -*-
"""
Noise maps: the A-weighted level over a grid of receivers, from point
sources, with the attenuations of ISO 9613-2.

Each source has a sound power level in the eight octave bands from
63 Hz to 8 kHz and a position. The level it gives at a receiver is its
power level less the attenuations along the path, which
`pytta.iso9613_2` computes: the spreading of the wave, the absorption
of the air, the effect of the ground, and a barrier when one stands
between the two. The contributions of all the sources add in energy and
the bands add with the A-weighting. Doing that for a grid of receivers
gives the map.

    * `receiver_level` is one receiver;
    * `noise_map` is the grid;
    * a barrier is a thin screen given by its two ends on the plan and
      its height. It counts for a pair of source and receiver when the
      line between them crosses it on the plan, with the path over its
      top edge; the paths around its ends are left out, so the map is
      too quiet close to the ends of a short barrier.

This is a calculation for a small scene, to see what distance, ground
and a barrier do. A noise map for a regulation needs what is not here:
the terrain, reflections from facades, line and area sources, the
emission models of roads and railways, and long-term meteorology.

Available functions and window:

    >>> pytta.noisemap.source(position, powerLevels)
    >>> pytta.noisemap.barrier(start, end, height)
    >>> pytta.noisemap.receiver_level(sources, receiver)
    >>> pytta.noisemap.noise_map(sources, x, y)
    >>> pytta.noisemap.NoiseMapPanel()
"""

import numpy as np

from . import iso9613_2
from .edu._demo import Demo


__all__ = ['source', 'barrier', 'receiver_level', 'noise_map',
           'NoiseMapPanel']


def source(position, powerLevels):
    """
    A point source.

    Parameters (default), (type):
    ------------------------------

        * position (), (tuple):
            x, y and height above the ground, in metres;

        * powerLevels (), (float | array-like):
            sound power level in the eight octave bands from 63 Hz to
            8 kHz, in dB re 1 pW. One value is taken for every band.
    """
    return {'position': tuple(float(value) for value in position),
            'powerLevels': np.broadcast_to(np.asarray(powerLevels,
                                                      dtype=float),
                                           (8,)).copy()}


def barrier(start, end, height):
    """A thin barrier: its two ends on the plan, each (x, y), and the
    height of its top edge above the ground, in metres."""
    return {'start': tuple(map(float, start)), 'end': tuple(map(float, end)),
            'height': float(height)}


def _crossing(first, second, screen):
    # Where the line from `first` to `second` crosses the screen on the
    # plan: the fraction of the way from `first`, or None.
    p = np.array(first[:2])
    r = np.array(second[:2]) - p
    q = np.array(screen['start'])
    s = np.array(screen['end']) - q
    denominator = r[0] * s[1] - r[1] * s[0]
    if abs(denominator) < 1e-12:
        return None
    along = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / denominator
    across = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / denominator
    if 0 < along < 1 and 0 <= across <= 1:
        return along
    return None


def receiver_level(sources, receiver, groundFactor=0.5, alpha=None,
                   barriers=()):
    """
    Level at one receiver.

    Parameters (default), (type):
    ------------------------------

        * sources (), (list):
            sources from `source`;

        * receiver (), (tuple):
            x, y and height of the receiver, in metres;

        * groundFactor (0.5), (float):
            ground factor G of ISO 9613-2, the same along the whole
            path: 0 for hard ground, 1 for porous ground;

        * alpha (None), (array-like):
            atmospheric attenuation coefficient of the eight bands, in
            dB/km. None takes that of 20 degrees Celsius and 70 %;

        * barriers (()), (list):
            barriers from `barrier`. For each pair the one with the
            largest attenuation counts;

    Return (type):
    --------------

        * LA (float):
            A-weighted level, in dB;

        * bands (ndarray):
            level in each of the eight octave bands, in dB, from all
            the sources.
    """
    if alpha is None:
        alpha = iso9613_2.table_alpha(20, 70)
    receiver = tuple(float(value) for value in receiver)
    energy = np.zeros(8)
    for item in sources:
        position = item['position']
        dp = max(float(np.hypot(receiver[0] - position[0],
                                receiver[1] - position[1])), 0.1)
        d = float(np.sqrt(dp**2 + (receiver[2] - position[2])**2))
        Agr = iso9613_2.ground(dp, position[2], receiver[2], groundFactor,
                               groundFactor, groundFactor)
        attenuation = iso9613_2.divergence(d) \
            + iso9613_2.atmospheric(alpha, d) + Agr
        screening = np.zeros(8)
        for screen in barriers:
            along = _crossing(position, receiver, screen)
            if along is None:
                continue
            # Height of the line of sight where it passes the screen.
            sight = position[2] + along * (receiver[2] - position[2])
            dss = float(np.sqrt((along * dp)**2
                                + (screen['height'] - position[2])**2))
            dsr = float(np.sqrt(((1 - along) * dp)**2
                                + (screen['height'] - receiver[2])**2))
            z = iso9613_2.path_difference(
                dss, dsr, d, blocked=screen['height'] > sight)
            screening = np.maximum(screening, iso9613_2.barrier(
                z, dss, dsr, d, Agr=Agr))
        energy += 10**((item['powerLevels'] - attenuation - screening) / 10)
    with np.errstate(divide='ignore'):
        bands = 10 * np.log10(energy)
    return float(iso9613_2.a_weighted_level(bands)), bands


def noise_map(sources, x, y, height=4., **options):
    """
    A-weighted level over a grid of receivers.

    Parameters (default), (type):
    ------------------------------

        * sources (), (list):
            sources from `source`;

        * x, y (), (array-like):
            coordinates of the columns and of the rows of the grid, in
            metres;

        * height (4.), (float):
            height of the receivers, in metres. 4 m is that of
            strategic noise maps, 1.5 m that of a person standing;

        * options:
            `groundFactor`, `alpha` and `barriers`, as in
            `receiver_level`;

    Return (type):
    --------------

        * levels (ndarray):
            (rows, columns), in dB.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    levels = np.empty((y.size, x.size))
    for row, yValue in enumerate(y):
        for column, xValue in enumerate(x):
            levels[row, column] = receiver_level(
                sources, (xValue, yValue, height), **options)[0]
    return levels


#: Spectrum of the sources of the panel over their overall power
#: level, in dB: a machine with most of its sound around 500 Hz.
_SHAPE = np.array([-8., -5., -3., 0., -2., -5., -10., -16.])


class NoiseMapPanel(Demo):
    """
    A site of 120 m by 80 m with two machines and a barrier: the map of
    the A-weighted level, with the level at a house marked on it. A
    higher barrier deepens the shadow up to the limit of 20 dB of the
    standard, soft ground lowers the levels far away, and the barrier
    does nothing for a receiver that sees the source past its end.
    """

    title = 'Noise map'
    figureSize = (10.5, 7)
    sliders = (('power', 'Power level of each machine [dB]', 80., 120.,
                100., 1.),
               ('height', 'Barrier height [m]', 0., 10., 4., 0.5),
               ('place', 'Barrier position x [m]', 30., 90., 45., 1.),
               ('ground', 'Ground factor (0 hard, 1 porous)', 0., 1., 0.5,
                0.1))
    choices = (('receivers', 'Receiver height', ('4 m', '1.5 m')),)
    house = (100., 40.)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self._colours = None

    def scene(self):
        """The sources and the barriers of the panel."""
        levels = self.values['power'] + _SHAPE \
            - 10 * np.log10(np.sum(10**(_SHAPE / 10)))
        sources = [source((20., 30., 2.), levels),
                   source((25., 55., 2.), levels)]
        barriers = []
        if self.values['height'] > 0:
            barriers.append(barrier((self.values['place'], 15.),
                                    (self.values['place'], 65.),
                                    self.values['height']))
        return sources, barriers

    def draw(self):
        sources, barriers = self.scene()
        height = float(self.values['receivers'].split()[0])
        x = np.arange(2.5, 120., 5.)
        y = np.arange(2.5, 80., 5.)
        options = dict(groundFactor=self.values['ground'], barriers=barriers)
        self.levels = noise_map(sources, x, y, height, **options)
        #: Level at the house, with the barrier and without it.
        self.atHouse = receiver_level(sources, self.house + (height,),
                                      **options)[0]
        self.withoutBarrier = receiver_level(
            sources, self.house + (height,),
            groundFactor=self.values['ground'])[0]
        axes = self.axes
        axes.clear()
        steps = np.arange(30, 96, 5)
        filled = axes.contourf(x, y, self.levels, levels=steps,
                               cmap='RdYlGn_r', extend='both')
        if self._colours is None:
            self._colours = self.figure.colorbar(filled, ax=axes, pad=0.02)
            self._colours.set_label('Level [dB(A)]')
        for item in sources:
            axes.plot(item['position'][0], item['position'][1], '*',
                      color='#4a148c', markersize=13)
        for screen in barriers:
            axes.plot([screen['start'][0], screen['end'][0]],
                      [screen['start'][1], screen['end'][1]],
                      color='#4a148c', linewidth=3)
        axes.plot(self.house[0], self.house[1], 's', color='C0',
                  markersize=9)
        axes.set_aspect('equal')
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
        axes.set_title('At the house: %.1f dB(A); without the barrier '
                       '%.1f dB(A)' % (self.atHouse, self.withoutBarrier),
                       fontsize=9)
