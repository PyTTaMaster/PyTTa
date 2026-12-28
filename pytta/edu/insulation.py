# -*- coding: utf-8 -*-
"""
Prediction of the sound insulation of single and double walls.

Before a wall is built, its transmission loss can be estimated from its
mass, its stiffness and, for a double wall, the gap between the leaves.
The model of Sharp, as given by Bies, Hansen and Howard (2017), section
7.2, draws the curve from a few frequencies:

    * a single panel follows the mass law, 6 dB more for each doubling of
      the mass or of the frequency, up to half its critical frequency fc,
      where the bending waves of the panel match the sound in the air and
      the insulation dips. Above fc it rises again, at 9 dB per octave,
      from a level set by the loss factor of the panel;
    * a double wall behaves as one panel with the mass of both up to the
      mass-air-mass resonance f0, where the two leaves bounce on the air
      between them. Above it the insulation grows at 18 dB per octave,
      up to the limiting frequency c / (2 pi d), from where it is the sum
      of the two leaves plus 6 dB.

The single number Rw is found by ISO 717-1:2013: the reference curve is
shifted in steps of 1 dB towards the predicted curve until the sum of the
unfavourable deviations is as large as possible without passing 32 dB.

Limits: the double wall is the ideal one, with sound absorbing material in
the cavity and no studs or other connections between the leaves, which a
real wall does not reach; the panels are large and the resonances of the
panel itself, at low frequencies, are left out. The predictions are for
teaching and for first estimates, and do not replace a measurement.

References:

    * D. A. Bies, C. H. Hansen, C. Q. Howard, "Engineering noise control",
      5th ed., CRC Press, 2017.
    * ISO 717-1:2013, "Rating of sound insulation in buildings and of
      building elements, Part 1: Airborne sound insulation".

Available functions and windows:

    >>> pytta.edu.insulation.BANDS
    >>> pytta.edu.insulation.critical_frequency(thickness, density, E)
    >>> pytta.edu.insulation.mass_law(frequencies, surfaceMass)
    >>> pytta.edu.insulation.single_panel(frequencies, surfaceMass, fc)
    >>> pytta.edu.insulation.mass_air_mass(m1, m2, gap)
    >>> pytta.edu.insulation.double_panel(frequencies, m1, m2, gap,
    ...                                   fc1, fc2)
    >>> pytta.edu.insulation.weighted_index(values)
    >>> pytta.edu.insulation.WallDesigner()
"""

import numpy as np

from ._demo import Demo


__all__ = ['BANDS', 'critical_frequency', 'mass_law', 'single_panel',
           'mass_air_mass', 'double_panel', 'weighted_index',
           'WallDesigner']

#: One-third octave bands of the rating of ISO 717-1, in Hz.
BANDS = np.array([100., 125., 160., 200., 250., 315., 400., 500., 630., 800.,
                  1000., 1250., 1600., 2000., 2500., 3150.])

# ISO 717-1:2013, Table 3: reference values for airborne sound.
_REFERENCE = np.array([33., 36., 39., 42., 45., 48., 51., 52., 53., 54., 55.,
                       56., 56., 56., 56., 56.])

_RHO_C = 1.206 * 343.


def critical_frequency(thickness, density, youngModulus, poisson=0.3,
                       speedOfSound=343.):
    """
    Critical frequency of a panel, in Hz: the frequency at which its
    bending waves travel at the speed of sound in the air,
    fc = c^2 / (2 pi) (m / B)^(1/2), with the surface mass m = rho h
    and the bending stiffness B = E h^3 / (12 (1 - nu^2)).

    Parameters (default), (type):
    ------------------------------

        * thickness (), (float):
            thickness h of the panel, in metres;

        * density (), (float):
            density of the material, in kg/m3;

        * youngModulus (), (float):
            Young's modulus E, in Pa;

        * poisson (0.3), (float):
            Poisson's ratio;

        * speedOfSound (343.), (float):
            speed of sound in the air, in m/s.
    """
    stiffness = youngModulus * thickness**3 / (12 * (1 - poisson**2))
    return speedOfSound**2 / (2 * np.pi) * np.sqrt(density * thickness
                                                   / stiffness)


def mass_law(frequencies, surfaceMass):
    """
    Field incidence mass law of a limp panel, in dB, for one-third
    octave bands: 10 lg(1 + (pi f m / (rho c))^2) - 5.5 (Bies et al.,
    2017, Equation 7.42).
    """
    f = np.asarray(frequencies, dtype=float)
    return 10 * np.log10(1 + (np.pi * f * surfaceMass / _RHO_C)**2) - 5.5


def single_panel(frequencies, surfaceMass, criticalFrequency,
                 lossFactor=0.01):
    """
    Transmission loss of a single panel by the model of Sharp.

    Below half the critical frequency it is the mass law. At and above
    the critical frequency it is
    10 lg(1 + (pi f m / (rho c))^2) + 10 lg(2 eta f / (pi fc)), up to
    where that meets the mass law again (Equation 7.44). Between fc / 2
    and fc the two are joined by a straight line over the logarithm of
    the frequency.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * surfaceMass (), (float):
            mass per unit area of the panel, in kg/m2;

        * criticalFrequency (), (float):
            critical frequency of the panel, in Hz, from
            `critical_frequency`;

        * lossFactor (0.01), (float):
            loss factor of the panel as mounted;

    Return (type):
    --------------

        * TL (ndarray):
            transmission loss at each frequency, in dB.
    """
    f = np.asarray(frequencies, dtype=float)
    fc, eta = float(criticalFrequency), float(lossFactor)

    def above(frequency):
        value = 10 * np.log10(1 + (np.pi * frequency * surfaceMass
                                   / _RHO_C)**2) \
            + 10 * np.log10(2 * eta * frequency / (np.pi * fc))
        return np.minimum(value, mass_law(frequency, surfaceMass))

    low, high = mass_law(fc / 2, surfaceMass), above(fc)
    middle = low + (high - low) * np.log(np.maximum(f, 1e-9) / (fc / 2)) \
        / np.log(2.)
    return np.where(f <= fc / 2, mass_law(f, surfaceMass),
                    np.where(f >= fc, above(f), middle))


def mass_air_mass(m1, m2, gap, speedOfSound=343., density=1.206):
    """
    Mass-air-mass resonance of a double wall, in Hz:
    f0 = 1 / (2 pi) (1.8 rho c^2 (m1 + m2) / (d m1 m2))^(1/2), with the
    surface masses in kg/m2 and the gap d in metres (Equation 7.62). The
    factor 1.8 is empirical.
    """
    return float(np.sqrt(1.8 * density * speedOfSound**2 * (m1 + m2)
                         / (gap * m1 * m2)) / (2 * np.pi))


def double_panel(frequencies, m1, m2, gap, fc1, fc2, lossFactor=0.01,
                 speedOfSound=343.):
    """
    Transmission loss of an ideal double wall by the model of Sharp
    (Equation 7.64).

    With TL1, TL2 and TLM the transmission losses of each leaf and of a
    single panel with the mass of both:

        * up to f0, TLM;
        * between f0 and the limiting frequency c / (2 pi d),
          TL1 + TL2 + 20 lg(2 k d), with k = 2 pi f / c;
        * above it, TL1 + TL2 + 6.

    It supposes sound absorbing material in the cavity and no
    connection between the leaves.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * m1, m2 (), (float):
            mass per unit area of each leaf, in kg/m2;

        * gap (), (float):
            width of the cavity, in metres;

        * fc1, fc2 (), (float):
            critical frequency of each leaf, in Hz;

        * lossFactor (0.01), (float):
            loss factor of the leaves;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * TL (ndarray):
            transmission loss at each frequency, in dB.
    """
    f = np.asarray(frequencies, dtype=float)
    f0 = mass_air_mass(m1, m2, gap, speedOfSound)
    limit = speedOfSound / (2 * np.pi * gap)
    TL1 = single_panel(f, m1, fc1, lossFactor)
    TL2 = single_panel(f, m2, fc2, lossFactor)
    # The two leaves as one: the critical frequency of the stiffer one.
    TLM = single_panel(f, m1 + m2, min(fc1, fc2), lossFactor)
    k = 2 * np.pi * f / speedOfSound
    with np.errstate(divide='ignore'):
        middle = TL1 + TL2 + 20 * np.log10(2 * k * gap)
    return np.where(f <= f0, TLM,
                    np.where(f < limit, np.maximum(middle, TLM),
                             TL1 + TL2 + 6))


def weighted_index(values):
    """
    Weighted sound reduction index Rw of ISO 717-1:2013, from the values
    in the sixteen one-third octave bands of `BANDS`.

    The reference curve is shifted in steps of 1 dB towards the curve
    until the sum of the unfavourable deviations, where the curve is
    below the reference, is as large as possible and not more than
    32.0 dB. Rw is the shifted reference at 500 Hz. The values are taken
    to one decimal place.

    Return (type):
    --------------

        * Rw (int):
            weighted sound reduction index, in dB;

        * deviations (ndarray):
            unfavourable deviation of each band, in dB.
    """
    values = np.floor(np.asarray(values, dtype=float) * 10 + 0.5) / 10
    if values.shape != (16,):
        raise ValueError("The rating takes the 16 one-third octave bands "
                         "from 100 Hz to 3150 Hz.")
    # Start with the reference well above the curve and come down to the
    # first shift whose deviations fit: that is the highest one.
    shift = int(np.ceil(np.max(values - _REFERENCE))) + 33
    while True:
        deviations = np.maximum(_REFERENCE + shift - values, 0.)
        if np.sum(deviations) <= 32.0 + 1e-9:
            return int(52 + shift), deviations
        shift -= 1


class WallDesigner(Demo):
    """
    A single or a double wall on sliders, with its predicted
    transmission loss by band, the mass law of the same mass and the
    weighted index Rw.

    Split a heavy single wall in two leaves with a gap and watch Rw
    rise without any added mass, and the mass-air-mass resonance move
    with the gap.
    """

    title = 'Sound insulation of a wall'
    sliders = (('m1', 'First leaf [kg/m2]', 5., 400., 20., 1.),
               ('fc1', 'Its critical frequency [Hz]', 60., 4000., 2500.,
                20.),
               ('m2', 'Second leaf [kg/m2]', 5., 400., 20., 1.),
               ('fc2', 'Its critical frequency [Hz]', 60., 4000., 2500.,
                20.),
               ('gap', 'Gap [mm]', 10., 300., 75., 5.),
               ('eta', 'Loss factor', 0.005, 0.2, 0.02, 0.005))
    choices = (('wall', 'Wall', ('single', 'double')),)
    figureSize = (10, 7.5)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('One-third octave band [Hz]')
        self.axes.set_ylabel('Transmission loss [dB]')
        index = np.arange(BANDS.size)
        self._curve, = self.axes.plot(index, 0 * index, 'o-',
                                      color='tab:blue', label='wall')
        self._law, = self.axes.plot(index, 0 * index, '--', color='0.5',
                                    label='mass law of the same mass')
        self._reference, = self.axes.plot(index, 0 * index, ':',
                                          color='tab:red',
                                          label='shifted reference curve')
        self.axes.set_xticks(index[::3])
        self.axes.set_xticklabels(['%g' % f for f in BANDS[::3]])
        self.axes.legend(fontsize=8, loc='upper left')

    def curve(self):
        """Predicted transmission loss in the bands of `BANDS`, in dB."""
        v = self.values
        if v['wall'] == 'single':
            return single_panel(BANDS, v['m1'], v['fc1'], v['eta'])
        return double_panel(BANDS, v['m1'], v['m2'], v['gap'] / 1000,
                            v['fc1'], v['fc2'], v['eta'])

    @property
    def Rw(self):
        """Weighted sound reduction index of the wall, in dB."""
        return weighted_index(self.curve())[0]

    def draw(self):
        v = self.values
        curve = self.curve()
        mass = v['m1'] + (v['m2'] if v['wall'] == 'double' else 0.)
        self._curve.set_ydata(curve)
        self._law.set_ydata(mass_law(BANDS, mass))
        self._reference.set_ydata(_REFERENCE + self.Rw - 52)
        self.axes.set_ylim(0, max(np.max(curve), 60.) + 10)
        text = 'Rw = %d dB, %g kg/m2' % (self.Rw, mass)
        if v['wall'] == 'double':
            text += ', mass-air-mass resonance at %.0f Hz' % mass_air_mass(
                v['m1'], v['m2'], v['gap'] / 1000)
        self.axes.set_title(text, fontsize=9)
