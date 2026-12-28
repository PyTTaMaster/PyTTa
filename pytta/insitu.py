# -*- coding: utf-8 -*-
"""
Absorption of a surface measured in situ by the subtraction method.

A loudspeaker points at the surface, with a microphone fixed between them,
close to the surface. Two impulse responses are measured with the same
loudspeaker and microphone, held at the same distance from each other: one
in front of the surface and one in the free field, away from any surface.
Their difference has the direct sound removed and keeps the reflection of
the surface, which a time window then separates from later reflections of
the room (Mommertz, 1995). The method is the one of the standards for
noise barriers and road surfaces.

The reflection factor at normal incidence is the ratio of the spectrum of
the reflection to that of the direct sound, corrected for the longer path
of the reflection:

    R(f) = (r_r / r_i) H_r(f) / H_i(f) exp(j k (r_r - r_i))

with r_i = d_source - d_mic the path of the direct sound and
r_r = d_source + d_mic that of the reflection, both distances measured
from the surface. The absorption coefficient is 1 - |R|^2.

Limits, as described by Cox and D'Antonio (2009), section 3.5, from where
the procedure was taken:

    * the correction takes the reflection as that of a plane wave. With a
      small sample, at oblique incidence or at low frequencies the result
      is wrong, and |R| can come out above 1;
    * the lowest frequency is set by the window, about one over its
      length, which is set by how soon other reflections arrive;
    * the two measurements have to be made at the same temperature: a
      change of 1 degree Celsius between them brings an error of about
      0.03 in the absorption coefficient;
    * the standards ISO 13472-1 and EN 1793-5 fix the geometry and the
      window. They were not at hand, so the window here is an argument
      and its default is a choice of this module.

References:

    * E. Mommertz, "Angle-dependent in-situ measurements of reflection
      coefficients using a subtraction technique", Applied Acoustics 46,
      251-263, 1995.
    * T. J. Cox, P. D'Antonio, "Acoustic absorbers and diffusers", 2nd
      ed., Taylor and Francis, 2009.

Available functions:

    >>> pytta.insitu.time_window(samplingRate, lead, flat, trail)
    >>> pytta.insitu.reflection_factor(surface, freeField, sourceDistance,
    ...                                micDistance)
    >>> pytta.insitu.absorption(R)
    >>> pytta.insitu.surface_impedance(R)
"""

import numpy as np


__all__ = ['time_window', 'reflection_factor', 'absorption',
           'surface_impedance']


def _response(ir, samplingRate):
    if hasattr(ir, 'systemSignal'):
        ir = ir.systemSignal
    if hasattr(ir, 'timeSignal'):
        samplingRate = ir.samplingRate
        ir = ir.timeSignal
    h = np.squeeze(np.asarray(ir, dtype=float))
    if h.ndim != 1:
        raise ValueError("An impulse response must have one channel.")
    return h, samplingRate


def time_window(samplingRate, lead=0.0005, flat=0.004, trail=0.002):
    """
    Window with a short rising edge, a flat part and a falling edge, the
    edges being halves of a Hann window.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (), (int):
            sampling rate, in Hz;

        * lead (0.0005), (float):
            length of the rising edge, in seconds, placed before the
            arrival of the sound;

        * flat (0.004), (float):
            length of the flat part, in seconds;

        * trail (0.002), (float):
            length of the falling edge, in seconds;

    Return (type):
    --------------

        * window (ndarray):
            the window;

        * numLead (int):
            number of samples of the rising edge, the position of the
            arrival of the sound in the window.
    """
    numLead, numFlat, numTrail = (int(round(t * samplingRate))
                                  for t in (lead, flat, trail))
    rise = 0.5 - 0.5 * np.cos(np.pi * (np.arange(numLead) + 0.5)
                              / max(numLead, 1))
    fall = 0.5 + 0.5 * np.cos(np.pi * (np.arange(numTrail) + 0.5)
                              / max(numTrail, 1))
    return np.r_[rise, np.ones(numFlat), fall], numLead


def reflection_factor(surface, freeField, sourceDistance, micDistance,
                      samplingRate=None, window=(0.0005, 0.004, 0.002),
                      speedOfSound=343.):
    """
    Reflection factor of a surface at normal incidence, by subtraction.

    The direct sound is found as the highest peak of the free-field
    response. The same window is placed there, for the direct sound, and
    2 d_mic / c later on the difference of the two responses, for the
    reflection.

    Parameters (default), (type):
    ------------------------------

        * surface (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response measured in front of the surface;

        * freeField (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response measured in the free field, with the same
            distance between loudspeaker and microphone, and the same
            delay of the measurement chain;

        * sourceDistance (), (float):
            distance from the loudspeaker to the surface, in metres;

        * micDistance (), (float):
            distance from the microphone to the surface, in metres;

        * samplingRate (None), (int):
            sampling rate of arrays. Not used with PyTTa objects;

        * window ((0.0005, 0.004, 0.002)), (tuple):
            lengths of the rising edge, the flat part and the falling
            edge of `time_window`, in seconds. The flat part and the
            falling edge have to end before the first unwanted
            reflection arrives;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * frequencies (ndarray):
            frequencies, in Hz. The result means something from about
            one over the length of the window;

        * R (ndarray):
            complex reflection factor.
    """
    surface, samplingRate = _response(surface, samplingRate)
    freeField, samplingRate2 = _response(freeField, samplingRate)
    if samplingRate is None:
        samplingRate = samplingRate2
    if samplingRate is None:
        raise ValueError("Arrays need their 'samplingRate'.")
    if surface.size != freeField.size:
        raise ValueError("The two responses must have the same length.")
    if not 0 < micDistance < sourceDistance:
        raise ValueError("The microphone is between the loudspeaker and "
                         "the surface: 0 < micDistance < sourceDistance.")
    shape, numLead = time_window(samplingRate, *window)
    direct = sourceDistance - micDistance
    reflected = sourceDistance + micDistance
    delay = (reflected - direct) / speedOfSound
    arrival = int(np.argmax(np.abs(freeField)))
    shift = int(round(delay * samplingRate))
    start = arrival - numLead
    if start < 0 or start + shift + shape.size > surface.size:
        raise ValueError("The window does not fit in the responses around "
                         "the direct sound and the reflection.")
    incident = freeField[start:start + shape.size] * shape
    difference = surface - freeField
    echo = difference[start + shift:start + shift + shape.size] * shape
    numFFT = int(2**np.ceil(np.log2(4 * shape.size)))
    freq = np.fft.rfftfreq(numFFT, 1 / samplingRate)
    # The window of the reflection was moved by a whole number of
    # samples, and the rest of the delay is put back as a phase.
    phase = np.exp(2j * np.pi * freq * (delay - shift / samplingRate))
    with np.errstate(divide='ignore', invalid='ignore'):
        R = (reflected / direct) * np.fft.rfft(echo, numFFT) \
            / np.fft.rfft(incident, numFFT) * phase
    return freq, R


def absorption(R):
    """
    Absorption coefficient alpha = 1 - |R|^2 from the reflection factor.
    """
    return 1 - np.abs(np.asarray(R))**2


def surface_impedance(R, characteristic=1.):
    """
    Surface impedance at normal incidence, Z = Z0 (1 + R) / (1 - R).

    With `characteristic` left at 1 the result is normalized by the
    characteristic impedance of the air. Give rho c, about 413 Pa s/m at
    20 degrees Celsius, for the impedance itself.
    """
    R = np.asarray(R)
    return characteristic * (1 + R) / (1 - R)
