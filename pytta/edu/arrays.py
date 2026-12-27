# -*- coding: utf-8 -*-
"""
Directivity of sources and microphones: line arrays, the piston and the
first-order patterns.

    * a line of N equal sources, a distance d apart, radiates most to the
      front and has the pattern
      sin(N x) / (N sin(x)), with x = k d (sin(theta) - sin(theta0)) / 2.
      Delaying each source by d sin(theta0) / c turns the beam to
      theta0. With a spacing above half a wavelength a second beam, a
      grating lobe, appears;
    * a rigid piston of radius a in a baffle has 2 J1(x) / x, with
      x = k a sin(theta): the pattern of a loudspeaker cone, which
      narrows as the frequency rises;
    * a first-order microphone adds a pressure and a pressure-gradient
      capsule: A + (1 - A) cos(theta), from the omnidirectional (A = 1)
      through the cardioid (A = 0.5) to the figure of eight (A = 0).

The directivity index is the level of the response on the axis over its
mean over the sphere, for patterns with symmetry around the axis.

Available functions and windows:

    >>> pytta.edu.arrays.line_array(theta, numSources, spacing, frequency)
    >>> pytta.edu.arrays.piston(theta, radius, frequency)
    >>> pytta.edu.arrays.first_order(theta, A)
    >>> pytta.edu.arrays.directivity_index(pattern)
    >>> pytta.edu.arrays.ArrayDemo()
    >>> pytta.edu.arrays.MicrophoneDemo()
"""

import numpy as np
from scipy import special

from ._demo import Demo


__all__ = ['line_array', 'piston', 'first_order', 'directivity_index',
           'ArrayDemo', 'MicrophoneDemo']

C0 = 343.


def line_array(theta, numSources, spacing, frequency, steer=0.,
               speedOfSound=C0):
    """
    Directivity of a line of equal point sources, far from it.

    Parameters (default), (type):
    ------------------------------

        * theta (), (array-like):
            angle from the direction perpendicular to the line, in
            radians;

        * numSources (), (int):
            number of sources, N;

        * spacing (), (float):
            distance between neighbouring sources, in metres;

        * frequency (), (float):
            frequency, in Hz;

        * steer (0.), (float):
            angle to which the beam is turned, in radians, by delaying
            each source by spacing sin(steer) / c more than the one
            before it;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * pattern (ndarray):
            response at each angle over the response in the direction
            of the beam, between -1 and 1.
    """
    theta = np.asarray(theta, dtype=float)
    k = 2 * np.pi * frequency / speedOfSound
    x = k * spacing * (np.sin(theta) - np.sin(steer)) / 2
    N = int(numSources)
    denominator = N * np.sin(x)
    with np.errstate(divide='ignore', invalid='ignore'):
        pattern = np.sin(N * x) / denominator
    # Where every source is in phase the ratio is 0 / 0: its limit is
    # 1, or -1 for an even number of sources half a period apart.
    aligned = np.isclose(denominator, 0., atol=1e-12)
    return np.where(aligned, np.cos(N * x) / np.cos(x), pattern)


def piston(theta, radius, frequency, speedOfSound=C0):
    """
    Directivity of a rigid circular piston in an infinite baffle, far
    from it: 2 J1(x) / x, with x = k a sin(theta). Its first zero is
    at x = 3.83.

    Parameters (default), (type):
    ------------------------------

        * theta (), (array-like):
            angle from the axis of the piston, in radians;

        * radius (), (float):
            radius of the piston, in metres;

        * frequency (), (float):
            frequency, in Hz;

        * speedOfSound (343.), (float):
            speed of sound, in m/s.
    """
    x = 2 * np.pi * frequency / speedOfSound * radius \
        * np.sin(np.asarray(theta, dtype=float))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x) < 1e-9, 1., 2 * special.j1(x) / x)


def first_order(theta, A):
    """
    Pattern of a first-order microphone, A + (1 - A) cos(theta), with
    the angle from its axis in radians. A = 1 is omnidirectional, 0.5
    the cardioid, 0.37 the supercardioid, 0.25 the hypercardioid and 0
    the figure of eight.
    """
    return A + (1 - A) * np.cos(np.asarray(theta, dtype=float))


def directivity_index(pattern, numPoints=20001):
    """
    Directivity index of a pattern with symmetry around its axis, in dB.

    DI = 10 lg(2 / integral of D(theta)^2 sin(theta) from 0 to pi), with
    the pattern D equal to 1 on the axis.

    Parameters (default), (type):
    ------------------------------

        * pattern (), (callable):
            function of the angle from the axis, in radians, that
            returns the response;

        * numPoints (20001), (int):
            points of the numerical integral;

    Return (type):
    --------------

        * DI (float):
            directivity index, in dB. 0 for an omnidirectional pattern,
            4.77 for the cardioid and for the figure of eight, 6.02 for
            the hypercardioid.
    """
    theta = np.linspace(0, np.pi, int(numPoints))
    values = np.asarray(pattern(theta), dtype=float)**2 * np.sin(theta)
    step = theta[1] - theta[0]
    integral = step * (np.sum(values) - 0.5 * (values[0] + values[-1]))
    return float(10 * np.log10(2 / integral))


class ArrayDemo(Demo):
    """
    The polar pattern of a line of sources, with their number, spacing,
    frequency and steering angle on sliders.
    """

    title = 'Line array'
    sliders = (('numSources', 'Number of sources', 1., 16., 6., 1.),
               ('spacing', 'Spacing [m]', 0.05, 1., 0.2, 0.01),
               ('frequency', 'Frequency [Hz]', 100., 4000., 800., 20.),
               ('steer', 'Steering [degrees]', -60., 60., 0., 1.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area, projection='polar')
        self.axes.set_theta_zero_location('N')
        self.axes.set_theta_direction(-1)
        self._theta = np.linspace(-np.pi, np.pi, 1441)
        self._line, = self.axes.plot(self._theta, 0 * self._theta,
                                     color='tab:blue')
        self.axes.set_ylim(-40, 0)
        self.axes.set_yticks([-30, -20, -10, 0])

    def pattern(self, theta):
        """Response of the array of the window at the angles `theta`, in
        radians."""
        v = self.values
        return line_array(theta, v['numSources'], v['spacing'],
                          v['frequency'], np.radians(v['steer']))

    @property
    def beamwidth(self):
        """Width of the main beam between its -6 dB points, in degrees,
        for a beam that is not steered."""
        theta = np.linspace(0, np.pi / 2, 9001)
        level = np.abs(line_array(theta, self.values['numSources'],
                                  self.values['spacing'],
                                  self.values['frequency']))
        below = np.flatnonzero(level < 0.5)
        return float(2 * np.degrees(theta[below[0]])) if below.size \
            else 180.

    def draw(self):
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(self.pattern(self._theta)))
        self._line.set_ydata(np.maximum(level, -40))
        wavelength = C0 / self.values['frequency']
        self.axes.set_title(
            'spacing %.2f wavelengths%s'
            % (self.values['spacing'] / wavelength,
               ', with grating lobes' if self.values['spacing'] > wavelength
               / (1 + abs(np.sin(np.radians(self.values['steer']))))
               else ''), fontsize=9)


class MicrophoneDemo(Demo):
    """
    The first-order microphone patterns, from the omnidirectional to the
    figure of eight, with the directivity index and the angle of the
    null.
    """

    title = 'First-order microphone patterns'
    sliders = (('A', 'Pressure part A', 0., 1., 0.5, 0.01),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area, projection='polar')
        self.axes.set_theta_zero_location('N')
        self.axes.set_theta_direction(-1)
        self._theta = np.linspace(-np.pi, np.pi, 721)
        self._line, = self.axes.plot(self._theta, 0 * self._theta,
                                     color='tab:red')
        self.axes.set_ylim(-30, 0)
        self.axes.set_yticks([-20, -10, 0])

    @property
    def index(self):
        """Directivity index of the pattern, in dB."""
        return directivity_index(lambda theta: first_order(
            theta, self.values['A']))

    @property
    def null(self):
        """Angle of the null from the axis, in degrees, or nan when the
        pattern has none."""
        A = self.values['A']
        if A > 0.5 or A == 1:
            return np.nan
        return float(np.degrees(np.arccos(-A / (1 - A))))

    def draw(self):
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(first_order(self._theta,
                                                     self.values['A'])))
        self._line.set_ydata(np.maximum(level, -30))
        null = self.null
        self.axes.set_title(
            'directivity index %.2f dB, %s'
            % (self.index, 'no null' if np.isnan(null)
               else 'null at %.0f degrees' % null), fontsize=9)
