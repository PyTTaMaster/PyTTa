# -*- coding: utf-8 -*-
"""
Vibration of systems with one and two degrees of freedom: the isolator
and the dynamic absorber.

    * a machine on springs passes to the floor the fraction
      T = ((1 + (2 z r)^2) / ((1 - r^2)^2 + (2 z r)^2))^(1/2) of its
      force, with r the frequency over the natural frequency of the
      mounting and z the damping ratio. Below r = 2^(1/2) the mounting
      makes things worse, at any damping, and above it more damping
      means less isolation;
    * a small mass on a spring, tuned to the frequency of the
      excitation and attached to a structure, takes the motion of the
      structure away at that frequency and leaves two resonances, one
      on each side. With the tuning and the damping of Den Hartog the
      two peaks are equal and as low as they can be.

The response with the absorber is found by solving the equations of
motion of the two masses at each frequency.

Reference:

    * J. P. Den Hartog, "Mechanical vibrations", 4th ed., McGraw-Hill,
      1956.

Available functions and windows:

    >>> pytta.edu.vibration.magnification(r, damping)
    >>> pytta.edu.vibration.transmissibility(r, damping)
    >>> pytta.edu.vibration.natural_frequency(staticDeflection)
    >>> pytta.edu.vibration.absorber_response(r, massRatio, tuning, damping)
    >>> pytta.edu.vibration.optimum_absorber(massRatio)
    >>> pytta.edu.vibration.IsolatorDemo()
    >>> pytta.edu.vibration.AbsorberDemo()
"""

import numpy as np

from ._demo import Demo


__all__ = ['magnification', 'transmissibility', 'natural_frequency',
           'absorber_response', 'optimum_absorber', 'IsolatorDemo',
           'AbsorberDemo']


def magnification(r, damping):
    """
    Displacement of a mass on a spring and a damper, driven by a force,
    over the displacement that the same force gives at rest:
    1 / ((1 - r^2)^2 + (2 z r)^2)^(1/2), with the frequency ratio
    r = f / fn and the damping ratio z.
    """
    r = np.asarray(r, dtype=float)
    return 1 / np.sqrt((1 - r**2)**2 + (2 * damping * r)**2)


def transmissibility(r, damping):
    """
    Force passed to the base over the force applied to the mass, which
    is also the motion of the mass over the motion of a moving base:
    ((1 + (2 z r)^2) / ((1 - r^2)^2 + (2 z r)^2))^(1/2).

    It is 1 at r = 2^(1/2) for any damping, above 1 below that ratio
    and below 1 above it.
    """
    r = np.asarray(r, dtype=float)
    return np.sqrt((1 + (2 * damping * r)**2)
                   / ((1 - r**2)**2 + (2 * damping * r)**2))


def natural_frequency(staticDeflection, gravity=9.81):
    """
    Natural frequency of a mass on linear springs, in Hz, from the
    deflection of the springs under its weight, in metres:
    fn = (g / d)^(1/2) / (2 pi). A deflection of 10 mm gives 5 Hz.
    """
    return np.sqrt(gravity / np.asarray(staticDeflection, dtype=float)) \
        / (2 * np.pi)


def absorber_response(r, massRatio, tuning=1., damping=0.,
                      mainDamping=0.):
    """
    Motion of a structure with a dynamic absorber attached to it.

    The structure is a mass m1 on a spring k1, driven by a force, and
    the absorber a mass m2 on a spring k2 and a damper c2, fixed to m1.
    The two equations of motion are solved at each frequency.

    Parameters (default), (type):
    ------------------------------

        * r (), (array-like):
            frequency over the natural frequency of the structure
            alone;

        * massRatio (), (float):
            m2 / m1;

        * tuning (1.), (float):
            natural frequency of the absorber alone over that of the
            structure alone;

        * damping (0.), (float):
            damping of the absorber, c2 / (2 m2 w1), with w1 the natural
            frequency of the structure, the ratio that Den Hartog uses;

        * mainDamping (0.), (float):
            damping ratio of the structure itself;

    Return (type):
    --------------

        * structure (ndarray):
            displacement of the structure over its static displacement
            under the same force, x1 k1 / F;

        * absorber (ndarray):
            displacement of the absorber mass, on the same scale.
    """
    r = np.atleast_1d(np.asarray(r, dtype=float))
    # With m1 = 1 and k1 = 1, so that w1 = 1 and the force 1 gives a
    # static displacement of 1.
    m2 = massRatio
    k2 = massRatio * tuning**2
    c2 = 2 * massRatio * damping
    c1 = 2 * mainDamping
    structure = np.empty(r.size)
    absorber = np.empty(r.size)
    for n, w in enumerate(r):
        matrix = np.array([
            [1 + k2 - w**2 + 1j * w * (c1 + c2), -k2 - 1j * w * c2],
            [-k2 - 1j * w * c2, k2 - m2 * w**2 + 1j * w * c2]])
        x = np.linalg.solve(matrix, [1., 0.])
        structure[n], absorber[n] = np.abs(x)
    return structure, absorber


def optimum_absorber(massRatio):
    """
    Tuning and damping of a dynamic absorber that give the structure
    two equal and lowest peaks (Den Hartog): tuning = 1 / (1 + mu) and
    damping = (3 mu / (8 (1 + mu)^3))^(1/2), with the peaks at
    (1 + 2 / mu)^(1/2) times the static displacement.

    Return (type):
    --------------

        * tuning (float):
            natural frequency of the absorber over that of the
            structure;

        * damping (float):
            c2 / (2 m2 w1);

        * peak (float):
            height of the two peaks.
    """
    mu = float(massRatio)
    return (1 / (1 + mu), np.sqrt(3 * mu / (8 * (1 + mu)**3)),
            np.sqrt(1 + 2 / mu))


class IsolatorDemo(Demo):
    """
    A machine on a resilient mounting: how much of its force reaches
    the floor, from its speed, the static deflection of the springs and
    their damping.
    """

    title = 'Vibration isolation'
    sliders = (('speed', 'Machine speed [rpm]', 300., 3600., 1500., 10.),
               ('deflection', 'Static deflection [mm]', 0.5, 50., 5., 0.5),
               ('damping', 'Damping ratio', 0.01, 0.5, 0.05, 0.01))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency over natural frequency')
        self.axes.set_ylabel('Transmissibility')
        self._r = np.geomspace(0.1, 10., 500)
        self._curve, = self.axes.loglog(self._r, self._r, color='tab:blue')
        self._point, = self.axes.plot([], [], 'o', color='tab:red')
        self.axes.axhline(1., color='0.6', linewidth=0.6)
        self.axes.axvline(np.sqrt(2), color='0.6', linewidth=0.6,
                          linestyle=':')
        self.axes.set_ylim(0.005, 60)

    @property
    def naturalFrequency(self):
        """Natural frequency of the mounting, in Hz."""
        return float(natural_frequency(self.values['deflection'] / 1000))

    @property
    def transmitted(self):
        """Fraction of the force that reaches the floor."""
        ratio = self.values['speed'] / 60 / self.naturalFrequency
        return float(transmissibility(ratio, self.values['damping']))

    def draw(self):
        zeta = self.values['damping']
        ratio = self.values['speed'] / 60 / self.naturalFrequency
        self._curve.set_ydata(transmissibility(self._r, zeta))
        self._point.set_data([ratio], [self.transmitted])
        T = self.transmitted
        self.axes.set_title(
            'natural frequency %.1f Hz, machine at %.1f Hz: %s'
            % (self.naturalFrequency, self.values['speed'] / 60,
               '%.0f %% of the force isolated' % (100 * (1 - T)) if T < 1
               else 'the mounting amplifies the force %.1f times' % T),
            fontsize=9)


class AbsorberDemo(Demo):
    """
    The response of a structure with a dynamic absorber, against the
    structure alone, with the mass, the tuning and the damping of the
    absorber on sliders.
    """

    title = 'Dynamic vibration absorber'
    sliders = (('massRatio', 'Mass ratio', 0.01, 0.5, 0.1, 0.01),
               ('tuning', 'Tuning', 0.5, 1.5, 1., 0.005),
               ('damping', 'Absorber damping', 0., 0.5, 0.02, 0.005))
    choices = (('preset', 'Set to', ('as on the sliders', 'optimum')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency over natural frequency')
        self.axes.set_ylabel('Displacement over static displacement')
        self._r = np.linspace(0.5, 1.5, 801)
        self._alone, = self.axes.semilogy(
            self._r, magnification(self._r, 0.01), color='0.6',
            linestyle='--', label='structure alone')
        self._with, = self.axes.semilogy(self._r, self._r, color='tab:blue',
                                         label='with the absorber')
        self.axes.set_ylim(0.05, 100)
        self.axes.legend(fontsize=8)

    def _settings(self):
        mu = self.values['massRatio']
        if self.values['preset'] == 'optimum':
            tuning, damping, _ = optimum_absorber(mu)
            return mu, tuning, damping
        return mu, self.values['tuning'], self.values['damping']

    @property
    def peak(self):
        """Highest displacement of the structure in the range shown."""
        return float(np.max(absorber_response(self._r, *self._settings(),
                                              mainDamping=0.01)[0]))

    def draw(self):
        mu, tuning, damping = self._settings()
        self._with.set_ydata(absorber_response(self._r, mu, tuning, damping,
                                               0.01)[0])
        self.axes.set_title('tuning %.3f, damping %.3f: highest peak %.1f'
                            % (tuning, damping, self.peak), fontsize=9)
