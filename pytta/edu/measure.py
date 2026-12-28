# -*- coding: utf-8 -*-
"""
A first room measurement for the laboratory: the impulse response of a
room with a sweep, a loudspeaker and a microphone, and what is read from
it.

`measure` plays an exponential sweep through the sound card, records the
room and deconvolves the recording into the impulse response. When there
is no sound card, or when asked, it does the same with a simulated room
in place of the real one: the sweep is convolved with the response of a
rectangular room by the image source method, noise is added, and the
result goes through the same deconvolution. A class can thus run the
whole script on any computer, and repeat it in a real room when there is
one.

What is recorded is not the room alone. The signal goes through the
sound card twice, through the loudspeaker and through the microphone, and
the response of all of them is in the result, with the latency of the
sound card as a delay at its start. The sound card can be taken out: a
first measurement with its output cabled to its input, the loopback,
gives the card alone, and the room measurement is then deconvolved by
that recording in place of the sweep:

    >>> card = measure(loopback=True)
    >>> room = measure(reference=card)

The loudspeaker and the microphone stay in the response. Taking them
out needs their own responses, measured in a free field.

It is written for teaching, with the steps in sight, and has no
calibration and no averaging. For
measurements that have to hold, PyTTa has `pytta.generate.measurement`
and `pytta.rooms`.

Available functions:

    >>> pytta.edu.measure.speed_of_sound(temperature, humidity, pressure)
    >>> pytta.edu.measure.sweep(samplingRate, duration)
    >>> pytta.edu.measure.deconvolve(recorded, excitation, samplingRate)
    >>> pytta.edu.measure.measure(simulate=False)
    >>> pytta.edu.measure.decay_curve(ir)
    >>> pytta.edu.measure.dynamic_range(ir)
"""

import numpy as np
import scipy.signal as ss

from . import auralization


__all__ = ['speed_of_sound', 'sweep', 'deconvolve', 'measure',
           'decay_curve', 'dynamic_range']


def speed_of_sound(temperature=20., humidity=50., pressure=101325.):
    """
    Speed of sound in air from the readings of a thermometer, a
    hygrometer and a barometer, in m/s.

    Air is taken as an ideal mixture of dry air and water vapour:
    c = (gamma R T / M)^(1/2), with the molar mass M and the ratio of
    specific heats gamma of the mixture. Water vapour is lighter than
    air, so humid air carries sound a little faster. The fraction of
    vapour comes from the relative humidity and from the saturation
    pressure of ISO 9613-1,
    p_sat = p_r 10^(-6.8346 (273.16 / T)^1.261 + 4.6151).

    The temperature matters most: 0.6 m/s for each degree. From dry to
    saturated air at 20 degrees the speed rises 1.3 m/s, and the
    pressure only enters through the fraction of vapour. As an ideal
    gas model it is good to about 0.1 %, which is 3 mm in 3 m.

    Parameters (default), (type):
    ------------------------------

        * temperature (20.), (float):
            air temperature, in degrees Celsius;

        * humidity (50.), (float):
            relative humidity, in percent;

        * pressure (101325.), (float):
            barometric pressure, in pascals;

    Return (type):
    --------------

        * c (float):
            speed of sound, in m/s. 343.2 m/s in dry air at 20 degrees.
    """
    kelvin = 273.15 + temperature
    saturation = 101325. * 10**(-6.8346 * (273.16 / kelvin)**1.261 + 4.6151)
    vapour = humidity / 100. * saturation / pressure
    molarMass = (1 - vapour) * 0.0289645 + vapour * 0.0180153
    # Heat capacity at constant pressure over R: 7/2 for dry air and 4
    # for water vapour at room temperature.
    heat = (1 - vapour) * 3.5 + vapour * 4.
    gamma = heat / (heat - 1)
    return float(np.sqrt(gamma * 8.314462 * kelvin / molarMass))


def sweep(samplingRate=44100, duration=3., minFreq=50., maxFreq=16000.):
    """
    Exponential sine sweep, with short fades at its two ends.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * duration (3.), (float):
            length of the sweep, in seconds;

        * minFreq (50.), (float), maxFreq (16000.), (float):
            first and last frequencies, in Hz;

    Return (type):
    --------------

        * excitation (ndarray):
            the sweep, with a peak of 1.
    """
    maxFreq = min(maxFreq, 0.45 * samplingRate)
    time = np.arange(int(round(duration * samplingRate))) / samplingRate
    excitation = ss.chirp(time, minFreq, duration, maxFreq,
                          method='logarithmic', phi=-90)
    fade = int(0.02 * samplingRate)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade))**2
    excitation[:fade] *= ramp
    excitation[-fade:] *= ramp[::-1]
    return excitation


def deconvolve(recorded, excitation, samplingRate, minFreq=50.,
               maxFreq=16000.):
    """
    Impulse response from a recording and the excitation that was
    played: the spectrum of one over the spectrum of the other, inside
    the band of the excitation. Outside it, where the excitation has no
    energy and the division would only raise noise, the result is set
    to zero.

    Parameters (default), (type):
    ------------------------------

        * recorded (), (ndarray):
            recording, at least as long as the excitation;

        * excitation (), (ndarray):
            signal that was played;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * minFreq (50.), (float), maxFreq (16000.), (float):
            band of the excitation, in Hz;

    Return (type):
    --------------

        * ir (ndarray):
            impulse response, with the length of the recording. Its
            first samples hold the delay of the chain: the latency of
            the sound card and the path through the air. It exists in
            the band of the excitation only, so a perfect impulse reads
            as a narrow pulse with the fraction of the full band that
            the excitation covers as its height.
    """
    recorded = np.asarray(recorded, dtype=float)
    size = recorded.size
    maxFreq = min(maxFreq, 0.45 * samplingRate)
    frequency = np.fft.rfftfreq(size, 1 / samplingRate)
    played = np.fft.rfft(excitation, size)
    inside = (frequency >= minFreq) & (frequency <= maxFreq)
    response = np.zeros(frequency.size, dtype=complex)
    response[inside] = np.fft.rfft(recorded)[inside] / played[inside]
    return np.fft.irfft(response, size)


#: Latency of the simulated sound card, in seconds.
LATENCY = 0.012


def _simulated_card(signal, samplingRate):
    # A delay, and the coupling capacitors of the card as a high-pass
    # filter at 20 Hz.
    b, a = ss.butter(1, 20., btype='highpass', fs=samplingRate)
    delay = int(round(LATENCY * samplingRate))
    return np.concatenate([np.zeros(delay), ss.lfilter(b, a, signal)])


def _simulated_recording(excitation, samplingRate, room, tail, noise,
                         seed):
    if room is None:
        recorded = np.concatenate([excitation,
                                   np.zeros(int(tail * samplingRate))])
    else:
        ir = auralization.image_source_ir(
            room['dimensions'], room['source'], room['receiver'],
            room['alpha'], samplingRate, tail,
            speedOfSound=speed_of_sound(**CONDITIONS))
        recorded = ss.fftconvolve(excitation, ir)
    recorded = _simulated_card(recorded, samplingRate)
    rng = np.random.default_rng(seed)
    level = np.sqrt(np.mean(recorded**2)) * 10**(-noise / 20)
    return recorded + level * rng.standard_normal(recorded.size)


#: The room of the simulated measurement: 8 m x 6 m x 3 m.
ROOM = {'dimensions': (8., 6., 3.), 'source': (2., 3., 1.5),
        'receiver': (5., 3.4, 1.2), 'alpha': 0.2}

#: The air of the simulated measurement, a warm and humid day: what the
#: thermometer, the hygrometer and the barometer would read.
CONDITIONS = {'temperature': 26., 'humidity': 65., 'pressure': 101000.}


def measure(simulate=False, samplingRate=44100, duration=3., tail=1.5,
            level=0.3, room=None, noise=50., seed=0, device=None,
            loopback=False, reference=None):
    """
    Measure the impulse response of a room, real or simulated.

    Parameters (default), (type):
    ------------------------------

        * simulate (False), (bool):
            True uses the simulated room. False plays and records
            through the sound card, and falls back to the simulated
            room when that is not possible;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * duration (3.), (float):
            length of the sweep, in seconds;

        * tail (1.5), (float):
            silence recorded after the sweep, in seconds, for the room
            to decay. It should be longer than the reverberation time;

        * level (0.3), (float):
            peak of the sweep sent to the sound card, from 0 to 1.
            Start low;

        * room (None), (dict):
            simulated room, with 'dimensions', 'source', 'receiver' and
            'alpha'. None takes `ROOM`;

        * noise (50.), (float):
            signal-to-noise ratio of the simulated recording, in dB;

        * seed (0), (int):
            seed of the simulated noise;

        * device (None), (int | tuple):
            device of `sounddevice`, None for the default one;

        * loopback (False), (bool):
            True says that the output of the sound card is cabled to
            its input, so that the measurement is of the card alone.
            With the real card it changes nothing in what is done: the
            cable is what makes it a loopback. In the simulation it
            leaves the room out;

        * reference (None), (dict):
            result of a loopback measurement with the same sampling
            rate and duration. The recording is deconvolved by the
            recording of the loopback in place of the sweep, which
            takes the response and the latency of the sound card out;

    Return (type):
    --------------

        * result (dict):

            - 'ir': impulse response: of the whole chain, or without
              the sound card when a `reference` was given;
            - 'latency': delay of the highest peak of the response, in
              seconds. In a loopback it is the latency of the card;
            - 'samplingRate': its sampling rate;
            - 'simulated': True when it came from the simulated room;
            - 'reason': why the sound card was not used, when it was
              asked for and was not;
            - 'recorded', 'excitation': the two signals, to look at.
    """
    excitation = sweep(samplingRate, duration)
    reason = ''
    recorded = None
    if not simulate:
        try:
            import sounddevice
            played = np.concatenate([level * excitation,
                                     np.zeros(int(tail * samplingRate))])
            recorded = sounddevice.playrec(
                played, samplingRate, channels=1, device=device,
                blocking=True)[:, 0] / level
        except Exception as error:
            reason = '%s: %s' % (type(error).__name__, error)
            recorded = None
    simulated = recorded is None
    if simulated:
        recorded = _simulated_recording(
            excitation, samplingRate, None if loopback else (room or ROOM),
            tail, noise, seed)
    if reference is None:
        ir = deconvolve(recorded, excitation, samplingRate)
    else:
        if reference['samplingRate'] != samplingRate \
                or reference['excitation'].size != excitation.size:
            raise ValueError("The reference has to be measured with the "
                             "same sampling rate and duration.")
        ir = deconvolve(recorded, reference['recorded'], samplingRate)
    return {'ir': ir, 'latency': float(np.argmax(np.abs(ir))
                                       / samplingRate),
            'samplingRate': samplingRate, 'simulated': simulated,
            'reason': reason, 'recorded': recorded,
            'excitation': excitation}


def decay_curve(ir):
    """
    Decay curve of an impulse response, in dB: the energy that is still
    to come at each instant, by the backward integration of Schroeder,
    over the total energy. It starts at 0 dB.
    """
    energy = np.asarray(ir, dtype=float)**2
    remaining = np.cumsum(energy[::-1])[::-1]
    with np.errstate(divide='ignore'):
        return 10 * np.log10(remaining / remaining[0])


def dynamic_range(ir, noiseFraction=0.1):
    """
    Peak of an impulse response over the rms of its noise, in dB, with
    the noise taken from its last part.

    Parameters (default), (type):
    ------------------------------

        * ir (), (ndarray):
            impulse response;

        * noiseFraction (0.1), (float):
            fraction of the end of the response taken as noise. The
            response has to have decayed before it;

    Return (type):
    --------------

        * range (float):
            in dB. A reverberation time read down to -25 dB needs some
            35 dB of it, and one read down to -35 dB some 45 dB.
    """
    ir = np.asarray(ir, dtype=float)
    last = ir[-max(int(noiseFraction * ir.size), 1):]
    return float(20 * np.log10(np.max(np.abs(ir))
                               / np.sqrt(np.mean(last**2))))
