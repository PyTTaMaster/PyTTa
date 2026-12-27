# -*- coding: utf-8 -*-
"""
Analysis of the voice: pitch, intensity, formants, jitter, shimmer and
harmonics-to-noise ratio.

The measures are the ones that phoneticians and voice clinicians take with
Praat (Boersma and Weenink), and they follow the published algorithms, so
that the numbers can be compared with that program:

    * the fundamental frequency by the autocorrelation method of Boersma
      (1993): the autocorrelation of each windowed frame is divided by
      that of the window, its maxima are the pitch candidates, and a path
      through the candidates of all frames is chosen by dynamic
      programming, which avoids octave jumps and decides where the signal
      is voiced;
    * the harmonics-to-noise ratio from the height r of the peak of the
      cross-correlation of two consecutive periods, 10 lg(r / (1 - r));
    * the intensity, the mean square in a sliding window;
    * the formants from the roots of a linear prediction polynomial
      computed by the method of Burg, on the signal resampled to twice the
      highest formant sought and pre-emphasized;
    * the glottal pulses, found one period apart by the cross-correlation
      of neighbouring periods, and from them the jitter (variation of the
      period) and the shimmer (variation of the amplitude).

This is an independent implementation written from the descriptions of the
algorithms. Praat is distributed under the GPL and no code of it is used.
Where a detail is not in the published descriptions (the exact windows,
the interpolation of the peaks, the amplitude that the shimmer takes), a
choice was made here and is stated in the docstring, and the result can
differ from Praat in the last digits. The tests compare both on a
synthetic vowel.

References:

    * P. Boersma, "Accurate short-term analysis of the fundamental
      frequency and the harmonics-to-noise ratio of a sampled sound",
      Proc. Institute of Phonetic Sciences 17, 97-110, Amsterdam, 1993.
    * J. P. Burg, "Maximum entropy spectral analysis", 37th Meeting of
      the Society of Exploration Geophysicists, 1967.

Available functions:

    >>> pytta.voice.pitch(signal)
    >>> pytta.voice.harmonicity(signal)
    >>> pytta.voice.intensity(signal)
    >>> pytta.voice.formants(signal)
    >>> pytta.voice.pulses(signal)
    >>> pytta.voice.jitter(pulseTimes)
    >>> pytta.voice.shimmer(signal, pulseTimes)
    >>> pytta.voice.report(signal)
"""

import numpy as np
import scipy.signal as ss


__all__ = ['pitch', 'harmonicity', 'intensity', 'formants', 'burg',
           'pulses', 'jitter', 'shimmer', 'report']


def _mono(signal, samplingRate):
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    x = np.squeeze(np.asarray(signal, dtype=float))
    if x.ndim != 1:
        raise ValueError("The signal must have one channel.")
    return x, float(samplingRate)


def _frame_times(duration, windowLength, timeStep):
    # Frames whose windows fit in the signal, centred in it.
    count = int(np.floor((duration - windowLength) / timeStep + 1e-9)) + 1
    if count < 1:
        raise ValueError("The signal is shorter than the analysis window "
                         "of %.3f s." % windowLength)
    first = duration / 2 - (count - 1) * timeStep / 2
    return first + timeStep * np.arange(count)


def _frame(x, fs, centre, numSamples):
    start = int(round(centre * fs - numSamples / 2))
    start = min(max(start, 0), x.size - numSamples)
    return x[start:start + numSamples]


def _candidates(x, fs, times, floor, ceiling, periodsPerWindow,
                maxCandidates):
    # For each frame: the lags and heights of the maxima of the
    # autocorrelation of the windowed signal over that of the window
    # (Boersma, 1993, Equation 9), and the peak of the frame.
    numSamples = int(round(periodsPerWindow / floor * fs))
    window = np.hanning(numSamples + 2)[1:-1]
    numFFT = int(2**np.ceil(np.log2(1.5 * numSamples)))
    ofWindow = np.fft.irfft(np.abs(np.fft.rfft(window, numFFT))**2)
    ofWindow = ofWindow / ofWindow[0]
    lowLag = max(int(np.floor(fs / ceiling)), 2)
    highLag = min(int(np.ceil(fs / floor)), numSamples // 2)
    halfPeak = int(round(0.5 / floor * fs))
    lags, heights, peaks = [], [], []
    for centre in times:
        frame = _frame(x, fs, centre, numSamples)
        frame = frame - np.mean(frame)
        middle = numSamples // 2
        peaks.append(np.max(np.abs(
            frame[max(middle - halfPeak, 0):middle + halfPeak + 1])))
        spectrum = np.abs(np.fft.rfft(frame * window, numFFT))**2
        r = np.fft.irfft(spectrum)
        if r[0] <= 0:
            lags.append(np.zeros(0))
            heights.append(np.zeros(0))
            continue
        r = (r / r[0])[:highLag + 2] / ofWindow[:highLag + 2]
        k = np.arange(lowLag, highLag + 1)
        isMax = (r[k] > r[k - 1]) & (r[k] >= r[k + 1]) & (r[k] > 0)
        k = k[isMax]
        # Parabola through the three points around each maximum.
        denominator = r[k - 1] - 2 * r[k] + r[k + 1]
        offset = np.where(denominator != 0,
                          0.5 * (r[k - 1] - r[k + 1]) / denominator, 0.)
        height = r[k] - 0.25 * (r[k - 1] - r[k + 1]) * offset
        # A height above 1 comes from the division by a small value of
        # the window autocorrelation, and is folded back (Boersma, 1993).
        height = np.where(height > 1, 1 / height, height)
        order = np.argsort(height)[::-1][:maxCandidates]
        lags.append((k + offset)[order] / fs)
        heights.append(height[order])
    return lags, heights, np.array(peaks)


def pitch(signal, samplingRate=None, floor=75., ceiling=600., timeStep=None,
          silenceThreshold=0.03, voicingThreshold=0.45, octaveCost=0.01,
          octaveJumpCost=0.35, voicedUnvoicedCost=0.14, maxCandidates=15):
    """
    Fundamental frequency over time, by the autocorrelation method of
    Boersma (1993).

    Each frame is three periods of `floor` long and weighted by a Hann
    window. The candidates of a frame are the maxima of its normalized
    autocorrelation between the lags 1 / ceiling and 1 / floor, with the
    strength r - octaveCost log2(floor lag), and one unvoiced candidate
    with the strength voicingThreshold + max(0, 2 - (peak of the frame /
    peak of the signal) / (silenceThreshold / (1 + voicingThreshold))).
    The path through the frames with the highest sum of strengths is
    kept, after taking off octaveJumpCost |log2(f1 / f2)| for each step
    between two voiced frames and voicedUnvoicedCost for each change
    between voiced and unvoiced, both scaled by 0.01 s / timeStep.

    The position of each maximum is refined with a parabola through
    three points of the autocorrelation, which is a choice of this
    function.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            sound with one channel;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

        * floor (75.), (float):
            lowest fundamental frequency sought, in Hz. It sets the
            length of the frames, 3 / floor;

        * ceiling (600.), (float):
            highest fundamental frequency sought, in Hz;

        * timeStep (None), (float):
            time between frames, in seconds. None takes 0.75 / floor;

        * silenceThreshold (0.03), (float):
            frames whose peak is below this fraction of the peak of the
            signal tend to be unvoiced;

        * voicingThreshold (0.45), (float):
            strength of the unvoiced candidate: a higher value makes
            fewer frames voiced;

        * octaveCost (0.01), (float):
            how much the higher of two candidates an octave apart is
            preferred;

        * octaveJumpCost (0.35), (float):
            cost of a change of one octave between two frames;

        * voicedUnvoicedCost (0.14), (float):
            cost of a change between voiced and unvoiced;

        * maxCandidates (15), (int):
            candidates kept in each frame;

    Return (type):
    --------------

        * times (ndarray):
            time of the centre of each frame, in seconds;

        * frequency (ndarray):
            fundamental frequency of each frame, in Hz, and nan where
            the frame is unvoiced;

        * strength (ndarray):
            height r of the autocorrelation peak of each voiced frame,
            from 0 to 1, and nan where unvoiced.
    """
    x, fs = _mono(signal, samplingRate)
    if not 0 < floor < ceiling <= fs / 2:
        raise ValueError("The limits must obey 0 < floor < ceiling <= half "
                         "the sampling rate.")
    if timeStep is None:
        timeStep = 0.75 / floor
    times = _frame_times(x.size / fs, 3 / floor, timeStep)
    lags, heights, peaks = _candidates(x, fs, times, floor, ceiling, 3.,
                                       maxCandidates)
    globalPeak = np.max(np.abs(x - np.mean(x)))
    if globalPeak == 0:
        nothing = np.full(times.size, np.nan)
        return times, nothing, nothing.copy()

    # Candidates of each frame: frequency (0 for unvoiced) and strength.
    frequencies, strengths = [], []
    for lag, height, peak in zip(lags, heights, peaks):
        unvoiced = voicingThreshold + max(
            0., 2 - (peak / globalPeak)
            / (silenceThreshold / (1 + voicingThreshold)))
        voiced = height - octaveCost * np.log2(floor * lag)
        frequencies.append(np.r_[0., 1 / lag])
        strengths.append(np.r_[unvoiced, voiced])

    # Path with the highest total strength (Viterbi).
    scale = 0.01 / timeStep
    best, back = [strengths[0]], []
    for k in range(1, times.size):
        previous, current = frequencies[k - 1], frequencies[k]
        bothVoiced = (previous[:, None] > 0) & (current[None, :] > 0)
        oneVoiced = (previous[:, None] > 0) != (current[None, :] > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            jump = np.abs(np.log2(previous[:, None] / current[None, :]))
        cost = np.where(bothVoiced, octaveJumpCost * jump, 0.) \
            + np.where(oneVoiced, voicedUnvoicedCost, 0.)
        total = best[-1][:, None] - scale * cost
        back.append(np.argmax(total, axis=0))
        best.append(np.max(total, axis=0) + strengths[k])
    choice = int(np.argmax(best[-1]))
    path = [choice]
    for step in reversed(back):
        choice = int(step[choice])
        path.append(choice)
    path = path[::-1]

    frequency = np.full(times.size, np.nan)
    strength = np.full(times.size, np.nan)
    for k, choice in enumerate(path):
        if choice > 0:
            frequency[k] = frequencies[k][choice]
            strength[k] = heights[k][choice - 1]
    return times, frequency, strength


def harmonicity(signal, samplingRate=None, floor=75., timeStep=0.01,
                silenceThreshold=0.1):
    """
    Harmonics-to-noise ratio over time, in dB, by cross-correlation.

    In each frame, a stretch of the sound one period of `floor` long is
    compared with the stretch that follows it at each lag up to
    1 / floor, by their normalized cross-correlation. Its highest
    maximum r is the fraction of the power that repeats after one
    period, and HNR = 10 lg(r / (1 - r)) (Boersma, 1993). A frame whose
    peak is below `silenceThreshold` times the peak of the signal has no
    value.

    The cross-correlation is used, and not the autocorrelation of
    `pitch`, because its short stretches follow a voice whose period
    and amplitude change from one cycle to the next.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate:
            as in `pitch`;

        * floor (75.), (float):
            lowest fundamental frequency, in Hz, which sets the length
            of the stretches and the longest lag;

        * timeStep (0.01), (float):
            time between frames, in seconds;

        * silenceThreshold (0.1), (float):
            fraction of the peak of the signal below which a frame is
            taken as silent;

    Return (type):
    --------------

        * times (ndarray):
            time of the centre of each frame, in seconds;

        * hnr (ndarray):
            harmonics-to-noise ratio of each frame, in dB, and nan for
            silent frames.
    """
    x, fs = _mono(signal, samplingRate)
    x = x - np.mean(x)
    numSamples = int(round(fs / floor))
    highLag = int(np.ceil(fs / floor))
    times = _frame_times(x.size / fs, 2 / floor, timeStep)
    globalPeak = np.max(np.abs(x))
    lags = np.arange(2, highLag + 1)
    hnr = np.full(times.size, np.nan)
    for k, centre in enumerate(times):
        values = np.full(lags.size, -1.)
        peak = 0.
        for n, lag in enumerate(lags):
            start = int(round(centre * fs - (numSamples + lag) / 2))
            if start < 0 or start + lag + numSamples > x.size:
                continue
            first = x[start:start + numSamples]
            second = x[start + lag:start + lag + numSamples]
            energy = np.sqrt(np.dot(first, first) * np.dot(second, second))
            if energy > 0:
                values[n] = np.dot(first, second) / energy
            peak = max(peak, np.max(np.abs(first)))
        if globalPeak == 0 or peak < silenceThreshold * globalPeak:
            continue
        inner = np.arange(1, lags.size - 1)
        maxima = inner[(values[inner] > values[inner - 1])
                       & (values[inner] >= values[inner + 1])]
        if maxima.size == 0:
            continue
        r = min(max(np.max(values[maxima]), 1e-12), 1 - 1e-12)
        hnr[k] = 10 * np.log10(r / (1 - r))
    return times, hnr


def intensity(signal, samplingRate=None, floor=100., timeStep=None,
              reference=2e-5):
    """
    Intensity over time, in dB.

    The mean square of the sound in a sliding Kaiser window (beta of
    20.24), 6.4 / floor long, whose effective length is 3.2 / floor so
    that a periodic sound at `floor` gives a steady curve. The mean of
    each frame is taken off first.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate:
            as in `pitch`. For a level in dB SPL the signal has to be
            calibrated in pascals;

        * floor (100.), (float):
            lowest fundamental frequency of the sound, in Hz;

        * timeStep (None), (float):
            time between frames, in seconds. None takes 0.8 / floor;

        * reference (2e-5), (float):
            reference of the level, in the unit of the signal;

    Return (type):
    --------------

        * times (ndarray):
            time of the centre of each frame, in seconds;

        * level (ndarray):
            intensity of each frame, in dB.
    """
    x, fs = _mono(signal, samplingRate)
    if timeStep is None:
        timeStep = 0.8 / floor
    numSamples = int(round(6.4 / floor * fs))
    window = ss.windows.kaiser(numSamples, 20.24)
    times = _frame_times(x.size / fs, 6.4 / floor, timeStep)
    level = np.empty(times.size)
    for k, centre in enumerate(times):
        frame = _frame(x, fs, centre, numSamples)
        frame = frame - np.mean(frame)
        with np.errstate(divide='ignore'):
            level[k] = 10 * np.log10(np.sum(window * frame**2)
                                     / np.sum(window) / reference**2)
    return times, level


def burg(x, order):
    """
    Linear prediction coefficients by the method of Burg.

    Returns the array a of length `order`, such that x[n] is predicted
    by sum(a[k] x[n - 1 - k]). The method minimizes the sum of the
    forward and backward prediction errors, and always gives a stable
    filter.
    """
    x = np.asarray(x, dtype=float)
    forward, backward = x[1:].copy(), x[:-1].copy()
    a = np.zeros(0)
    for _ in range(int(order)):
        denominator = np.dot(forward, forward) + np.dot(backward, backward)
        k = 2 * np.dot(forward, backward) / denominator if denominator > 0 \
            else 0.
        a = np.r_[a - k * a[::-1], k]
        forward, backward = (forward - k * backward)[1:], \
            (backward - k * forward)[:-1]
    return a


def formants(signal, samplingRate=None, maxFormant=5500., numFormants=5,
             windowLength=0.025, timeStep=None, preEmphasis=50.):
    """
    Formant frequencies and bandwidths over time, by linear prediction
    with the method of Burg.

    The sound is resampled to twice `maxFormant`, pre-emphasized by
    x[n] - exp(-2 pi preEmphasis / fs) x[n - 1], and cut in frames with a
    Gaussian window, twice `windowLength` long so that its effective
    length is `windowLength`. In each frame a predictor of order
    2 numFormants is computed, and each pair of complex roots of its
    polynomial, at the angle w and radius rho, is a formant at
    w fs / (2 pi) with the bandwidth -ln(rho) fs / pi. Roots below 50 Hz
    and within 50 Hz of `maxFormant` are dropped.

    Use a `maxFormant` of about 5000 Hz for an adult male voice, 5500 Hz
    for an adult female voice and more for a child. The predictor always
    returns the number of formants asked for, whether or not the vocal
    tract has that many below `maxFormant`: a wrong `maxFormant` splits
    a formant in two or merges two in one.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate:
            as in `pitch`;

        * maxFormant (5500.), (float):
            highest formant frequency sought, in Hz;

        * numFormants (5), (int):
            number of formants sought below `maxFormant`;

        * windowLength (0.025), (float):
            effective length of the frames, in seconds;

        * timeStep (None), (float):
            time between frames, in seconds. None takes a quarter of
            `windowLength`;

        * preEmphasis (50.), (float):
            frequency above which the spectrum is raised by 6 dB per
            octave, in Hz;

    Return (type):
    --------------

        * times (ndarray):
            time of the centre of each frame, in seconds;

        * frequency (ndarray):
            (frames, numFormants), in Hz, from the lowest formant, with
            nan where a frame has fewer formants;

        * bandwidth (ndarray):
            bandwidth of each formant, in Hz, with the same shape.
    """
    x, fs = _mono(signal, samplingRate)
    duration = x.size / fs
    target = 2 * maxFormant
    if target < fs:
        ratio = np.round(target), np.round(fs)
        divisor = np.gcd(int(ratio[0]), int(ratio[1]))
        x = ss.resample_poly(x, int(ratio[0]) // divisor,
                             int(ratio[1]) // divisor)
        fs = target
    x = np.r_[x[0], x[1:] - np.exp(-2 * np.pi * preEmphasis / fs) * x[:-1]]
    if timeStep is None:
        timeStep = windowLength / 4
    numSamples = int(round(2 * windowLength * fs))
    position = np.arange(numSamples) - (numSamples - 1) / 2
    window = (np.exp(-48 * position**2 / (numSamples + 1)**2)
              - np.exp(-12.)) / (1 - np.exp(-12.))
    times = _frame_times(duration, 2 * windowLength, timeStep)
    frequency = np.full((times.size, int(numFormants)), np.nan)
    bandwidth = np.full((times.size, int(numFormants)), np.nan)
    for k, centre in enumerate(times):
        frame = _frame(x, fs, centre, numSamples) * window
        if not np.any(frame):
            continue
        a = burg(frame, 2 * int(numFormants))
        roots = np.roots(np.r_[1., -a])
        roots = roots[roots.imag > 0]
        f = np.angle(roots) * fs / (2 * np.pi)
        b = -np.log(np.abs(roots)) * fs / np.pi
        keep = (f > 50) & (f < fs / 2 - 50)
        order = np.argsort(f[keep])[:int(numFormants)]
        frequency[k, :order.size] = f[keep][order]
        bandwidth[k, :order.size] = b[keep][order]
    return times, frequency, bandwidth


def _similarity(x, fs, first, second, period):
    # Normalized cross-correlation of two stretches one period long,
    # centred at the times `first` and `second`.
    half = int(round(period * fs / 2))
    a0, b0 = int(round(first * fs)) - half, int(round(second * fs)) - half
    if a0 < 0 or b0 < 0 or a0 + 2 * half > x.size or b0 + 2 * half > x.size:
        return -1.
    a, b = x[a0:a0 + 2 * half], x[b0:b0 + 2 * half]
    energy = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / energy) if energy > 0 else -1.


def _next_pulse(x, fs, current, period, direction):
    # The time, between 0.8 and 1.25 periods away, where the sound is
    # most like the stretch around the current pulse.
    steps = np.arange(int(np.floor(0.8 * period * fs)),
                      int(np.ceil(1.25 * period * fs)) + 1)
    values = np.array([_similarity(x, fs, current,
                                   current + direction * s / fs, period)
                       for s in steps])
    k = int(np.argmax(values))
    offset = 0.
    if 0 < k < steps.size - 1:
        denominator = values[k - 1] - 2 * values[k] + values[k + 1]
        if denominator != 0:
            offset = 0.5 * (values[k - 1] - values[k + 1]) / denominator
    return current + direction * (steps[k] + offset) / fs, values[k]


def pulses(signal, samplingRate=None, floor=75., ceiling=600.,
           pitchTrack=None):
    """
    Times of the glottal pulses of the voiced parts of a sound.

    In each voiced stretch of the pitch contour, the first pulse is put
    at the highest absolute value of the sound within one period of the
    middle of the stretch. From there the next pulse, to each side, is
    the time between 0.8 and 1.25 periods away where the sound is most
    like the stretch around the current pulse, by the normalized
    cross-correlation of two stretches one period long, with the
    maximum refined by a parabola. The period comes from the pitch
    contour at the current pulse.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate:
            as in `pitch`;

        * floor, ceiling (75., 600.), (float):
            limits of the pitch analysis, in Hz;

        * pitchTrack (None), (tuple):
            (times, frequency) already computed with `pitch`. None
            computes it;

    Return (type):
    --------------

        * times (ndarray):
            time of each pulse, in seconds, in rising order.
    """
    x, fs = _mono(signal, samplingRate)
    if pitchTrack is None:
        pitchTrack = pitch(x, fs, floor, ceiling)[:2]
    times, frequency = np.asarray(pitchTrack[0]), np.asarray(pitchTrack[1])
    voiced = np.isfinite(frequency)
    if not np.any(voiced):
        return np.zeros(0)
    step = times[1] - times[0] if times.size > 1 else 0.01
    found = []
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        tStart, tStop = times[start] - step / 2, times[stop - 1] + step / 2

        def period(t):
            return 1 / np.interp(t, times[start:stop], frequency[start:stop])

        middle = (tStart + tStop) / 2
        T = period(middle)
        i0 = max(int(round((middle - T) * fs)), 0)
        i1 = min(int(round((middle + T) * fs)), x.size)
        first = (i0 + int(np.argmax(np.abs(x[i0:i1])))) / fs
        stretch = [first]
        for direction in (-1, 1):
            current = first
            while True:
                candidate, likeness = _next_pulse(x, fs, current,
                                                  period(current), direction)
                if likeness < 0.3 or not tStart <= candidate <= tStop:
                    break
                stretch.append(candidate)
                current = candidate
        found.extend(stretch)
    return np.sort(np.array(found))


def _periods(pulseTimes, shortest, longest, maxFactor):
    periods = np.diff(np.asarray(pulseTimes, dtype=float))
    valid = (periods >= shortest) & (periods <= longest)
    return periods, valid, maxFactor


def _perturbation(values, valid, maxFactor, span):
    # Mean absolute difference between each value and the mean of the
    # `span` values around it, over the mean value. Only runs of `span`
    # valid values whose neighbours differ by less than `maxFactor`
    # count.
    half = span // 2
    differences, used = [], []
    for k in range(half, values.size - half) if span > 1 else []:
        run = values[k - half:k + half + 1]
        if not np.all(valid[k - half:k + half + 1]):
            continue
        ratios = run[1:] / run[:-1]
        if np.any(ratios > maxFactor) or np.any(ratios < 1 / maxFactor):
            continue
        differences.append(abs(values[k] - np.mean(run)))
        used.append(values[k])
    if not differences:
        return np.nan
    return float(np.mean(differences) / np.mean(values[valid]))


def _local(values, valid, maxFactor):
    differences = []
    for k in range(1, values.size):
        if valid[k] and valid[k - 1]:
            ratio = values[k] / values[k - 1]
            if 1 / maxFactor <= ratio <= maxFactor:
                differences.append(abs(values[k] - values[k - 1]))
    if not differences:
        return np.nan
    return float(np.mean(differences) / np.mean(values[valid]))


def jitter(pulseTimes, shortest=0.0001, longest=0.02, maxFactor=1.3):
    """
    Jitter, the variation of the period from one glottal pulse to the
    next.

    With the periods T_i between consecutive pulses, as fractions of the
    mean period:

        * 'local': mean of |T_i - T_(i-1)|;
        * 'rap', relative average perturbation: mean of |T_i - mean of
          T_(i-1), T_i and T_(i+1)|;
        * 'ppq5', five-point period perturbation quotient: the same with
          the mean of the five periods around T_i;
        * 'ddp': 3 times the rap, the mean absolute second difference of
          the periods.

    Periods outside `shortest` and `longest`, and pairs of neighbouring
    periods whose ratio is above `maxFactor`, are left out: they are
    taken as the edges of voiced parts and not as jitter.

    Parameters (default), (type):
    ------------------------------

        * pulseTimes (), (array-like):
            times of the glottal pulses, in seconds, from `pulses`;

        * shortest, longest (0.0001, 0.02), (float):
            shortest and longest period that counts, in seconds;

        * maxFactor (1.3), (float):
            largest ratio between neighbouring periods that counts;

    Return (type):
    --------------

        * result (dict):
            'local', 'rap', 'ppq5' and 'ddp', as fractions (multiply by
            100 for percent), and 'meanPeriod' in seconds.
    """
    periods, valid, maxFactor = _periods(pulseTimes, shortest, longest,
                                         maxFactor)
    if not np.any(valid):
        return {'local': np.nan, 'rap': np.nan, 'ppq5': np.nan,
                'ddp': np.nan, 'meanPeriod': np.nan}
    rap = _perturbation(periods, valid, maxFactor, 3)
    return {'local': _local(periods, valid, maxFactor), 'rap': rap,
            'ppq5': _perturbation(periods, valid, maxFactor, 5),
            'ddp': 3 * rap, 'meanPeriod': float(np.mean(periods[valid]))}


def shimmer(signal, pulseTimes, samplingRate=None, shortest=0.0001,
            longest=0.02, maxFactor=1.3, maxAmplitudeFactor=1.6):
    """
    Shimmer, the variation of the amplitude from one glottal period to
    the next.

    The amplitude A_i of a pulse is the rms value of the sound in a Hann
    window one period long centred on the pulse. As fractions of the
    mean amplitude:

        * 'local': mean of |A_i - A_(i-1)|;
        * 'apq3' and 'apq5', amplitude perturbation quotients: mean of
          |A_i - mean of the 3, or 5, amplitudes around A_i|;
        * 'dda': 3 times the apq3;
        * 'localdB': mean of |20 lg(A_i / A_(i-1))|, in dB.

    The periods that count are those of `jitter`, and neighbouring
    amplitudes whose ratio is above `maxAmplitudeFactor` are left out.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            sound with one channel;

        * pulseTimes (), (array-like):
            times of the glottal pulses, in seconds, from `pulses`;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

        * shortest, longest, maxFactor:
            as in `jitter`;

        * maxAmplitudeFactor (1.6), (float):
            largest ratio between neighbouring amplitudes that counts;

    Return (type):
    --------------

        * result (dict):
            'local', 'apq3', 'apq5' and 'dda' as fractions, and
            'localdB' in dB.
    """
    x, fs = _mono(signal, samplingRate)
    pulseTimes = np.asarray(pulseTimes, dtype=float)
    periods, valid, maxFactor = _periods(pulseTimes, shortest, longest,
                                         maxFactor)
    amplitudes = np.zeros(periods.size)
    for k in range(periods.size):
        i0 = int(round((pulseTimes[k] - periods[k] / 2) * fs))
        i1 = int(round((pulseTimes[k] + periods[k] / 2) * fs))
        if 0 <= i0 < i1 <= x.size:
            window = np.hanning(i1 - i0)
            amplitudes[k] = np.sqrt(np.sum(window * x[i0:i1]**2)
                                    / np.sum(window))
    valid = valid & (amplitudes > 0)
    if k and np.any(valid):
        ratio = periods[1:] / periods[:-1]
        steady = np.r_[True, (ratio <= maxFactor) & (ratio >= 1 / maxFactor)]
        valid = valid & steady
    if not np.any(valid):
        return {'local': np.nan, 'apq3': np.nan, 'apq5': np.nan,
                'dda': np.nan, 'localdB': np.nan}
    apq3 = _perturbation(amplitudes, valid, maxAmplitudeFactor, 3)
    decibels = [abs(20 * np.log10(amplitudes[k] / amplitudes[k - 1]))
                for k in range(1, amplitudes.size)
                if valid[k] and valid[k - 1]
                and 1 / maxAmplitudeFactor
                <= amplitudes[k] / amplitudes[k - 1] <= maxAmplitudeFactor]
    return {'local': _local(amplitudes, valid, maxAmplitudeFactor),
            'apq3': apq3,
            'apq5': _perturbation(amplitudes, valid, maxAmplitudeFactor, 5),
            'dda': 3 * apq3,
            'localdB': float(np.mean(decibels)) if decibels else np.nan}


def report(signal, samplingRate=None, start=None, end=None, floor=75.,
           ceiling=600., maxFormant=5500.):
    """
    Voice report of a sound, or of a stretch of it.

    The pitch, the pulses, the harmonicity and the formants are computed
    on the whole sound, and the statistics are taken between `start` and
    `end`.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate:
            as in `pitch`;

        * start, end (None), (float):
            limits of the stretch, in seconds. None takes the start and
            the end of the sound;

        * floor, ceiling (75., 600.), (float):
            limits of the pitch analysis, in Hz;

        * maxFormant (5500.), (float):
            highest formant sought, in Hz;

    Return (type):
    --------------

        * result (dict):

            - 'duration': length of the stretch, in seconds;
            - 'pitch': dict with 'median', 'mean', 'std', 'min' and
              'max', in Hz;
            - 'unvoiced': fraction of the pitch frames that are
              unvoiced;
            - 'numPulses': number of glottal pulses;
            - 'jitter': the dict of `jitter`;
            - 'shimmer': the dict of `shimmer`;
            - 'hnr': mean harmonics-to-noise ratio, in dB;
            - 'formants': mean frequency of each formant over the
              voiced frames, in Hz.
    """
    x, fs = _mono(signal, samplingRate)
    start = 0. if start is None else float(start)
    end = x.size / fs if end is None else float(end)
    if not 0 <= start < end <= x.size / fs + 1e-9:
        raise ValueError("The stretch must lie inside the sound.")

    def inside(t):
        return (t >= start) & (t <= end)

    times, frequency, _ = pitch(x, fs, floor, ceiling)
    points = pulses(x, fs, floor, ceiling, (times, frequency))
    points = points[inside(points)]
    f0 = frequency[inside(times)]
    voiced = f0[np.isfinite(f0)]
    hnrTimes, hnr = harmonicity(x, fs, floor)
    hnr = hnr[inside(hnrTimes)]
    formantTimes, formantFrequency, _ = formants(x, fs, maxFormant)
    isVoiced = np.isfinite(np.interp(formantTimes, times,
                                     np.where(np.isfinite(frequency), 1.,
                                              np.nan)))
    chosen = formantFrequency[inside(formantTimes) & isVoiced]

    def statistic(function, values):
        return float(function(values)) if values.size else np.nan

    with np.errstate(invalid='ignore'):
        meanFormants = np.nanmean(chosen, axis=0) if chosen.size \
            else np.full(formantFrequency.shape[1], np.nan)
    return {'duration': end - start,
            'pitch': {'median': statistic(np.median, voiced),
                      'mean': statistic(np.mean, voiced),
                      'std': statistic(np.std, voiced),
                      'min': statistic(np.min, voiced),
                      'max': statistic(np.max, voiced)},
            'unvoiced': float(np.mean(~np.isfinite(f0))) if f0.size
            else np.nan,
            'numPulses': int(points.size),
            'jitter': jitter(points),
            'shimmer': shimmer(x, points, fs),
            'hnr': statistic(np.nanmean, hnr[np.isfinite(hnr)]),
            'formants': meanFormants}
