# -*- coding: utf-8 -*-
"""
Verification of octave-band and fractional-octave-band filters against
the acceptance limits of IEC 61260-1:2014.

The standard does not tell how to build a filter. It gives, for class 1
and class 2, the range in which the relative attenuation has to lie at
each frequency: close to zero in the pass-band, and at least so many
decibels in the stop-bands (Table 1). The limits are given for the octave
band and are taken to any fraction 1/b with Formulas (9) and (10), and
between the breakpoints they are interpolated on a logarithmic frequency
axis (5.10.6).

With them a filter of PyTTa, or any digital filter given as second-order
sections, can be checked band by band:

    >>> filters = pytta.generate.octfilter(order=4, nthOct=3)
    >>> report = pytta.iec61260.check_octfilter(filters)
    >>> report['class']        # 1, 2 or 0 for each band

What the check finds for the filters of PyTTa at 44.1 kHz, from 20 Hz to
20 kHz: with order 4, the default, the 31 one-third-octave bands and the
11 octave bands are within class 1. With order 3 the three highest
one-third-octave bands are not, and with order 2 no band is within either
class. With order 6 four bands (160 Hz, 1.6 kHz, 12.5 kHz and 16 kHz) are
within class 2 only: PyTTa centres its bands on the nominal frequencies,
which for those are about 1 % away from the exact ones, and a steep filter
then crosses the limit at the band edge.

The check covers the relative attenuation only, which is the shape of
the filter. The standard also has requirements that belong to an
instrument and not to a formula: linear operating range, time
invariance, anti-alias filtering, the sum of the output signals,
environmental and electromagnetic conditions. They are not covered, so a
band that passes here has the shape of the class, and a filter set is
not thereby an instrument of that class.

A digital filter is checked up to half its sampling rate, where its
response ends. For the highest bands the breakpoints of the stop-band
above the band may lie beyond that, and are then not checked.

The limits and formulas were read in IEC 61260-1:2014.

Available functions:

    >>> pytta.iec61260.exact_frequency(index, fraction)
    >>> pytta.iec61260.acceptance_limits(omega, filterClass, fraction)
    >>> pytta.iec61260.relative_attenuation(sos, frequency, samplingRate)
    >>> pytta.iec61260.check_filter(sos, centre, samplingRate)
    >>> pytta.iec61260.check_octfilter(filters)
"""

import numpy as np
import scipy.signal as ss


__all__ = ['G', 'exact_frequency', 'acceptance_limits',
           'relative_attenuation', 'check_filter', 'check_octfilter']

#: Octave frequency ratio, Formula (1).
G = 10**(3 / 10)

# Table 1, for the high side. Exponents of G for the octave band.
_PASS_EXPONENTS = np.array([0., 1 / 8, 1 / 4, 3 / 8, 1 / 2])
_PASS_MAXIMUM = {1: np.array([0.4, 0.5, 0.7, 1.4, 5.3]),
                 2: np.array([0.6, 0.7, 0.9, 1.7, 5.8])}
_PASS_MINIMUM = {1: -0.4, 2: -0.6}
_STOP_EXPONENTS = np.array([1 / 2, 1., 2., 3., 4.])
_STOP_MINIMUM = {1: np.array([1.2, 16.6, 40.5, 60., 70.]),
                 2: np.array([0.8, 15.6, 39.5, 54., 60.])}


def exact_frequency(index, fraction=1, reference=1000.):
    """
    Exact mid-band frequency of the band of a given index, in Hz:
    f_r G^(x/b) when b is odd (Formula 2) and f_r G^((2x+1)/(2b)) when b
    is even (Formula 3), with G = 10^(3/10) and f_r = 1000 Hz.
    """
    index = np.asarray(index, dtype=float)
    if fraction % 2:
        return reference * G**(index / fraction)
    return reference * G**((2 * index + 1) / (2 * fraction))


def _breakpoints(exponents, fraction):
    # Formula (9): from the octave band to the fraction 1/b.
    octave = G**exponents
    return 1 + (G**(1 / (2 * fraction)) - 1) / (G**0.5 - 1) * (octave - 1)


def acceptance_limits(omega, filterClass=1, fraction=1):
    """
    Acceptance limits on the relative attenuation at the normalized
    frequency omega = f / f_m (Table 1, with Formulas 9 and 10 and the
    interpolation of 5.10.6).

    Parameters (default), (type):
    ------------------------------

        * omega (), (array-like):
            frequency over the exact mid-band frequency of the filter;

        * filterClass (1), (int):
            1 or 2;

        * fraction (1), (int):
            b of the bandwidth designator 1/b: 1 for octave bands, 3
            for one-third-octave bands;

    Return (type):
    --------------

        * minimum (ndarray):
            least relative attenuation allowed, in dB;

        * maximum (ndarray):
            greatest relative attenuation allowed, in dB, infinite in
            the stop-bands. The band edges themselves count as
            pass-band.
    """
    if filterClass not in (1, 2):
        raise ValueError("'filterClass' is 1 or 2.")
    omega = np.asarray(omega, dtype=float)
    # Formula (10): the low side mirrors the high side.
    high = np.log10(np.where(omega >= 1, omega, 1 / omega))
    passBand = np.log10(_breakpoints(_PASS_EXPONENTS, fraction))
    stopBand = np.log10(_breakpoints(_STOP_EXPONENTS, fraction))
    inside = high <= passBand[-1] * (1 + 1e-12)
    minimum = np.where(inside, _PASS_MINIMUM[filterClass],
                       np.interp(high, stopBand,
                                 _STOP_MINIMUM[filterClass]))
    maximum = np.where(inside,
                       np.interp(high, passBand,
                                 _PASS_MAXIMUM[filterClass]), np.inf)
    return minimum, maximum


def relative_attenuation(sos, frequency, samplingRate,
                         referenceAttenuation=0.):
    """
    Relative attenuation of a digital filter given as second-order
    sections, in dB, at the given frequencies in Hz: the attenuation
    less the reference attenuation, which is 0 dB for a filter of unit
    gain in its pass-band.
    """
    _, response = ss.sosfreqz(np.ascontiguousarray(sos),
                              np.asarray(frequency, dtype=float),
                              fs=samplingRate)
    with np.errstate(divide='ignore'):
        return -20 * np.log10(np.abs(response)) - referenceAttenuation


def check_filter(sos, centre, samplingRate, filterClass=1, fraction=1,
                 referenceAttenuation=0., pointsPerBand=200):
    """
    Check one band-pass filter against the limits of a class.

    Parameters (default), (type):
    ------------------------------

        * sos (), (ndarray):
            second-order sections of the filter, (sections, 6);

        * centre (), (float):
            mid-band frequency of the filter, in Hz;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * filterClass (1), (int):
            1 or 2;

        * fraction (1), (int):
            b of the bandwidth designator;

        * referenceAttenuation (0.), (float):
            reference attenuation of the filter set, in dB;

        * pointsPerBand (200), (int):
            frequencies checked within each band width, on a
            logarithmic axis from G^-5 to G^5 of the mid-band
            frequency, up to half the sampling rate;

    Return (type):
    --------------

        * result (dict):

            - 'passes': True when the attenuation is within the limits
              at every frequency checked;
            - 'margin': smallest distance to a limit, in dB. Negative
              when a limit is broken, by that much;
            - 'worstFrequency': frequency of that smallest distance,
              in Hz;
            - 'frequency', 'attenuation', 'minimum', 'maximum': the
              curves, to plot.
    """
    span = np.log10(G) * 5
    count = int(pointsPerBand * 10 * fraction) + 1
    omega = 10**np.linspace(-span, span, count)
    # The breakpoints themselves are checked too.
    edges = _breakpoints(np.concatenate([_PASS_EXPONENTS,
                                         _STOP_EXPONENTS]), fraction)
    omega = np.unique(np.concatenate([omega, edges, 1 / edges]))
    frequency = omega * centre
    keep = frequency < 0.4999 * samplingRate
    omega, frequency = omega[keep], frequency[keep]
    attenuation = relative_attenuation(sos, frequency, samplingRate,
                                       referenceAttenuation)
    minimum, maximum = acceptance_limits(omega, filterClass, fraction)
    distance = np.minimum(attenuation - minimum, maximum - attenuation)
    worst = int(np.argmin(distance))
    return {'passes': bool(distance[worst] >= 0),
            'margin': float(distance[worst]),
            'worstFrequency': float(frequency[worst]),
            'frequency': frequency, 'attenuation': attenuation,
            'minimum': minimum, 'maximum': maximum}


def check_octfilter(filters, referenceAttenuation=0.):
    """
    Check every band of an `OctFilter` of PyTTa against the two classes.

    Each band is checked at the exact mid-band frequency of the
    standard that is closest to its own centre, so a set built on base 2
    is judged at the frequencies of the standard, as it has to be.

    Parameters (default), (type):
    ------------------------------

        * filters (), (OctFilter):
            filter set, e.g. from `pytta.generate.octfilter`;

        * referenceAttenuation (0.), (float):
            reference attenuation of the set, in dB;

    Return (type):
    --------------

        * report (dict):

            - 'centre': centre frequency of each band of the set, in
              Hz;
            - 'exact': exact mid-band frequency of the standard for
              each band, in Hz;
            - 'class': 1 when the band is within the limits of class 1,
              2 when only within those of class 2, and 0 when within
              neither;
            - 'margin1', 'margin2': smallest distance to the limits of
              each class, in dB, negative when broken;
            - 'worstFrequency': where the class 1 margin is smallest,
              in Hz.
    """
    fraction = int(filters.nthOct)
    centres = np.asarray(filters.center, dtype=float)
    if fraction % 2:
        index = np.round(fraction * np.log10(centres / 1000.) / 0.3)
    else:
        index = np.round(fraction * np.log10(centres / 1000.) / 0.3 - 0.5)
    exact = exact_frequency(index, fraction)
    classes, margin1, margin2, worst = [], [], [], []
    for band in range(centres.size):
        results = [check_filter(filters.sos[:, :, band], exact[band],
                                filters.samplingRate, filterClass,
                                fraction, referenceAttenuation)
                   for filterClass in (1, 2)]
        classes.append(1 if results[0]['passes']
                       else 2 if results[1]['passes'] else 0)
        margin1.append(results[0]['margin'])
        margin2.append(results[1]['margin'])
        worst.append(results[0]['worstFrequency'])
    return {'centre': centres, 'exact': exact, 'class': np.array(classes),
            'margin1': np.array(margin1), 'margin2': np.array(margin2),
            'worstFrequency': np.array(worst)}
