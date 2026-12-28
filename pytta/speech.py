# -*- coding: utf-8 -*-
"""
Prediction of speech intelligibility: SII and STOI.

Two measures that complement the speech transmission index:

    * the speech intelligibility index (SII) of ANSI S3.5-1997, from the
      spectra of the speech and of the noise at the listener, in the 18
      one-third octave bands from 160 Hz to 8 kHz. It is for steady noise
      and linear processing;
    * the short-time objective intelligibility (STOI) of Taal et al.
      (2011) and its extended version (ESTOI) of Jensen and Taal (2016),
      from the clean speech and the degraded or processed speech. They are
      for noisy speech after nonlinear processing, such as noise reduction
      and speech enhancement, where the SII does not apply.

Sources. The procedure and the tables of the SII were read in Loizou
(2013), section 11.4.1.5 and Table 11.3, which reproduces them from the
standard. The band importance function is not tabulated there, and the one
used here, for average speech, could not be checked against the text of
the standard: its values add to 1, and another function can be given.
STOI and ESTOI were written from the papers and agree with pystoi 0.4.1,
an implementation validated against the code of the authors, to 1e-14
for signals at 10 kHz and to 5e-5 for signals at 16 kHz and 44.1 kHz.

References:

    * ANSI S3.5-1997, "Methods for calculation of the speech
      intelligibility index".
    * P. C. Loizou, "Speech enhancement: theory and practice", 2nd ed.,
      CRC Press, 2013.
    * C. H. Taal, R. C. Hendriks, R. Heusdens, J. Jensen, "An algorithm
      for intelligibility prediction of time-frequency weighted noisy
      speech", IEEE Trans. Audio Speech Lang. Process. 19 (7), 2011.
    * J. Jensen, C. H. Taal, "An algorithm for predicting the
      intelligibility of speech masked by modulated noise maskers",
      IEEE/ACM Trans. Audio Speech Lang. Process. 24 (11), 2016.

Available functions:

    >>> pytta.speech.SII_BANDS
    >>> pytta.speech.standard_speech_spectrum(vocalEffort)
    >>> pytta.speech.spectrum_level(signal)
    >>> pytta.speech.sii(speech, noise, threshold)
    >>> pytta.speech.stoi(clean, processed, samplingRate)
"""

import numpy as np
import scipy.signal as ss


__all__ = ['SII_BANDS', 'standard_speech_spectrum', 'spectrum_level',
           'sii', 'stoi']

#: Centre frequencies of the 18 one-third octave bands of the SII, in Hz.
SII_BANDS = np.array([160., 200., 250., 315., 400., 500., 630., 800., 1000.,
                      1250., 1600., 2000., 2500., 3150., 4000., 5000.,
                      6300., 8000.])

# Reference internal noise spectrum level, in dB.
_INTERNAL_NOISE = np.array([0.6, -1.7, -3.9, -6.1, -8.2, -9.7, -10.8, -11.9,
                            -12.5, -13.5, -15.4, -17.7, -21.2, -24.2, -25.9,
                            -23.6, -15.8, -7.1])

# Standard speech spectrum level for each vocal effort, in dB.
_SPEECH = {
    'normal': [32.41, 34.48, 34.75, 33.98, 34.59, 34.27, 32.06, 28.30,
               25.01, 23.00, 20.15, 17.32, 13.18, 11.55, 9.33, 5.31, 2.59,
               1.13],
    'raised': [33.81, 33.92, 38.98, 38.57, 39.11, 40.15, 38.78, 36.37,
               33.86, 31.89, 28.58, 25.32, 22.35, 20.15, 16.78, 11.47, 7.67,
               5.07],
    'loud': [35.29, 37.76, 41.55, 43.78, 43.30, 44.85, 45.55, 44.05, 42.16,
             40.53, 37.70, 34.39, 30.98, 28.21, 25.41, 18.35, 13.87, 11.39],
    'shout': [30.77, 36.65, 42.50, 46.51, 47.40, 49.24, 51.21, 51.44, 51.31,
              49.63, 47.65, 44.32, 40.80, 38.13, 34.41, 28.24, 23.45,
              20.72],
}

# Band importance function for average speech.
_IMPORTANCE = np.array([0.0083, 0.0095, 0.0150, 0.0289, 0.0440, 0.0578,
                        0.0653, 0.0711, 0.0818, 0.0844, 0.0882, 0.0898,
                        0.0868, 0.0844, 0.0771, 0.0527, 0.0364, 0.0185])


def standard_speech_spectrum(vocalEffort='normal'):
    """
    Standard speech spectrum level of ANSI S3.5-1997 in the 18 bands of
    `SII_BANDS`, in dB, for the vocal effort 'normal', 'raised', 'loud' or
    'shout' (overall levels of 62.35, 68.34, 74.85 and 82.3 dB at 1 m).
    """
    try:
        return np.array(_SPEECH[vocalEffort])
    except KeyError:
        raise ValueError("'vocalEffort' is 'normal', 'raised', 'loud' or "
                         "'shout'.") from None


def spectrum_level(signal, samplingRate=None):
    """
    Spectrum level of a signal in the 18 one-third octave bands of the
    SII, in dB re 20 uPa per hertz: the level of each band minus
    10 lg of its bandwidth.

    The power of each band is the sum of the power spectrum between the
    band edges, fc 2^(-1/6) and fc 2^(1/6), over the whole signal. The
    signal has to be calibrated in pascals and to be measured, or taken
    to, the position of the centre of the head of the listener, with the
    listener absent.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            sound pressure, in pascals. An array holds one channel, or
            one per column;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

    Return (type):
    --------------

        * level (ndarray):
            spectrum level, (18,) for one channel or (18, channels).
    """
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    x = np.array(signal, dtype=float, ndmin=2)
    if x.shape[0] == 1:
        x = x.T
    if samplingRate / 2 < SII_BANDS[-1] * 2**(1 / 6):
        raise ValueError("The sampling rate does not reach the 8 kHz band.")
    numSamples = x.shape[0]
    freq = np.fft.rfftfreq(numSamples, 1 / samplingRate)
    # One-sided power spectrum whose sum is the mean square of the signal.
    power = 2 * np.abs(np.fft.rfft(x, axis=0))**2 / numSamples**2
    power[0] /= 2
    if numSamples % 2 == 0:
        power[-1] /= 2
    level = np.empty((SII_BANDS.size, x.shape[1]))
    for k, fc in enumerate(SII_BANDS):
        low, high = fc * 2**(-1 / 6), fc * 2**(1 / 6)
        inBand = (freq >= low) & (freq < high)
        with np.errstate(divide='ignore'):
            level[k] = 10 * np.log10(np.sum(power[inBand], axis=0)
                                     / (high - low) / (2e-5)**2)
    return level[:, 0] if level.shape[1] == 1 else level


def sii(speech, noise=None, threshold=None, importance=None,
        details=False):
    """
    Speech intelligibility index of ANSI S3.5-1997, one-third octave band
    procedure.

    The steps, as in Loizou (2013), Equations (11.75) to (11.84), with E
    the speech level and N the noise level of each band:

        1. self-masking V = E - 24, B = max(V, N), slope of the spread of
           masking C = -80 + 0.6 (B + 10 lg(F) - 6.353), and the
           equivalent masking spectrum Z, which adds to the noise of a
           band the masking that spreads from every band below it;
        2. internal noise X = reference + hearing threshold, and the
           disturbance D = max(Z, X);
        3. level distortion L = 1 - (E - U - 10) / 160, at most 1, with U
           the standard speech spectrum at normal vocal effort;
        4. band audibility K = (E - D + 15) / 30, from 0 to 1, and
           A = L K;
        5. SII = sum of I A over the bands, with the band importance I.

    Parameters (default), (type):
    ------------------------------

        * speech (), (array-like | str):
            equivalent speech spectrum level in the 18 bands of
            `SII_BANDS`, in dB, or a vocal effort for the standard
            spectrum ('normal', 'raised', 'loud', 'shout');

        * noise (None), (array-like):
            equivalent noise spectrum level in the 18 bands, in dB. None
            means no noise (-50 dB);

        * threshold (None), (array-like):
            equivalent hearing threshold level in the 18 bands, in dB.
            None means 0 dB;

        * importance (None), (array-like):
            band importance function, 18 values that add to 1. None
            takes the function for average speech;

        * details (False), (bool):
            also return a dict with the arrays of each step;

    Return (type):
    --------------

        * SII (float):
            the index, from 0 to 1;

        * steps (dict):
            only with details=True: 'masking' (Z), 'disturbance' (D),
            'distortion' (L), 'audibility' (K) and 'importance' (I).
    """
    def bands(values, name, default=None):
        if values is None:
            return np.full(18, default, dtype=float)
        values = np.asarray(values, dtype=float)
        if values.shape != (18,):
            raise ValueError("'%s' must hold the 18 bands of SII_BANDS."
                             % name)
        return values

    if isinstance(speech, str):
        speech = standard_speech_spectrum(speech)
    E = bands(speech, 'speech')
    N = bands(noise, 'noise', -50.)
    T = bands(threshold, 'threshold', 0.)
    I = bands(importance, 'importance', 0.) if importance is not None \
        else _IMPORTANCE
    if abs(np.sum(I) - 1) > 1e-3:
        raise ValueError("The band importance function must add to 1.")

    B = np.maximum(E - 24, N)
    C = -80 + 0.6 * (B + 10 * np.log10(SII_BANDS) - 6.353)
    Z = np.empty(18)
    Z[0] = B[0]
    for k in range(1, 18):
        spread = B[:k] + 3.32 * C[:k] * np.log10(0.89 * SII_BANDS[k]
                                                 / SII_BANDS[:k])
        Z[k] = 10 * np.log10(10**(0.1 * N[k]) + np.sum(10**(0.1 * spread)))
    D = np.maximum(Z, _INTERNAL_NOISE + T)
    L = np.minimum(1 - (E - np.array(_SPEECH['normal']) - 10) / 160, 1.)
    K = np.clip((E - D + 15) / 30, 0., 1.)
    index = float(np.sum(I * L * K))
    if details:
        return index, {'masking': Z, 'disturbance': D, 'distortion': L,
                       'audibility': K, 'importance': np.array(I)}
    return index


# STOI ---------------------------------------------------------------------

_FS = 10000         # sampling rate of the analysis, in Hz
_FRAME = 256        # frame length, in samples (25.6 ms)
_NFFT = 512
_NUM_BANDS = 15     # one-third octave bands
_MIN_FREQ = 150     # centre frequency of the first band, in Hz
_SEGMENT = 30       # frames in a segment (384 ms)
_BETA = -15.        # lower bound of the signal-to-distortion ratio, in dB
_RANGE = 40.        # dynamic range of the frames that are kept, in dB


def _third_octave_matrix():
    freq = np.linspace(0, _FS, _NFFT + 1)[:_NFFT // 2 + 1]
    centre = 2.**(np.arange(_NUM_BANDS) / 3) * _MIN_FREQ
    matrix = np.zeros((_NUM_BANDS, freq.size))
    for band, fc in enumerate(centre):
        low = np.argmin((freq - fc * 2**(-1 / 6))**2)
        high = np.argmin((freq - fc * 2**(1 / 6))**2)
        matrix[band, low:high] = 1
    return matrix


def _frames(x, window):
    # Frames start every half frame and stop before the one that would
    # end exactly at the last sample, as in the code of the authors.
    start = np.arange(0, x.size - _FRAME, _FRAME // 2)
    index = np.arange(_FRAME)[None, :] + start[:, None]
    return x[index] * window


def _remove_silent_frames(x, y, window):
    # Frames of the clean speech more than 40 dB below its loudest frame
    # are dropped from both signals, which are put back by overlap-add.
    hop = _FRAME // 2
    xFrames, yFrames = _frames(x, window), _frames(y, window)
    energy = 20 * np.log10(np.linalg.norm(xFrames, axis=1)
                           + np.finfo(float).eps)
    keep = energy > np.max(energy) - _RANGE
    xFrames, yFrames = xFrames[keep], yFrames[keep]
    length = (xFrames.shape[0] - 1) * hop + _FRAME
    xOut, yOut = np.zeros(length), np.zeros(length)
    for k in range(xFrames.shape[0]):
        xOut[k * hop:k * hop + _FRAME] += xFrames[k]
        yOut[k * hop:k * hop + _FRAME] += yFrames[k]
    return xOut, yOut


def _unit_rows(a):
    a = a - np.mean(a, axis=-1, keepdims=True)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True)
                + np.finfo(float).eps)


def stoi(clean, processed, samplingRate=None, extended=False):
    """
    Short-time objective intelligibility of processed speech.

    STOI (Taal et al., 2011) compares the temporal envelopes of the clean
    and of the processed speech in 15 one-third octave bands from 150 Hz
    to 4.3 kHz, in segments of 384 ms, and averages their correlation. It
    grows with the intelligibility and stays, in practice, between 0 and
    1. ESTOI (Jensen and Taal, 2016) also normalizes each segment across
    the bands, which makes it follow the intelligibility in modulated
    noise.

    The two signals have to be aligned in time and to have the same
    length. The analysis runs at 10 kHz: a signal at another rate is
    resampled with `scipy.signal.resample_poly`, which is not the
    resampler of the authors, so the value can differ from theirs in the
    fifth decimal place.

    Parameters (default), (type):
    ------------------------------

        * clean (), (SignalObj | ndarray):
            clean speech, one channel;

        * processed (), (SignalObj | ndarray):
            the same speech after noise, reverberation or processing;

        * samplingRate (None), (int):
            sampling rate of the arrays. Not used with SignalObj;

        * extended (False), (bool):
            True for ESTOI;

    Return (type):
    --------------

        * d (float):
            the intelligibility measure. To turn it into a percentage of
            words understood, a mapping fitted to the speech material is
            needed, which the papers give for their own material.
    """
    if hasattr(clean, 'timeSignal'):
        samplingRate = clean.samplingRate
        clean = clean.timeSignal
    if hasattr(processed, 'timeSignal'):
        processed = processed.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    x = np.squeeze(np.asarray(clean, dtype=float))
    y = np.squeeze(np.asarray(processed, dtype=float))
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("'clean' and 'processed' must have one channel "
                         "and the same length.")
    if samplingRate != _FS:
        divisor = np.gcd(int(samplingRate), _FS)
        x = ss.resample_poly(x, _FS // divisor, int(samplingRate) // divisor)
        y = ss.resample_poly(y, _FS // divisor, int(samplingRate) // divisor)

    window = np.hanning(_FRAME + 2)[1:-1]
    x, y = _remove_silent_frames(x, y, window)
    xBands = np.sqrt(_third_octave_matrix() @ np.abs(
        np.fft.rfft(_frames(x, window), _NFFT, axis=1).T)**2)
    yBands = np.sqrt(_third_octave_matrix() @ np.abs(
        np.fft.rfft(_frames(y, window), _NFFT, axis=1).T)**2)
    numFrames = xBands.shape[1]
    if numFrames < _SEGMENT:
        raise ValueError("The speech is too short: after the silent frames "
                         "are removed, at least 30 frames (384 ms) are "
                         "needed.")
    # Segments (segment, band, frame) of 30 frames, one starting at each
    # frame.
    start = np.arange(numFrames - _SEGMENT + 1)
    index = start[:, None] + np.arange(_SEGMENT)[None, :]
    xSeg = np.transpose(xBands[:, index], (1, 0, 2))
    ySeg = np.transpose(yBands[:, index], (1, 0, 2))

    if extended:
        # Rows (bands) and then columns (frames) with zero mean and unit
        # norm; the measure is the mean correlation of the columns.
        xn = np.swapaxes(_unit_rows(np.swapaxes(_unit_rows(xSeg), 1, 2)),
                         1, 2)
        yn = np.swapaxes(_unit_rows(np.swapaxes(_unit_rows(ySeg), 1, 2)),
                         1, 2)
        return float(np.sum(xn * yn) / (_SEGMENT * xSeg.shape[0]))

    eps = np.finfo(float).eps
    # The processed segment is scaled to the energy of the clean one and
    # clipped where it exceeds it by more than -beta dB.
    scale = np.linalg.norm(xSeg, axis=2, keepdims=True) \
        / (np.linalg.norm(ySeg, axis=2, keepdims=True) + eps)
    yClipped = np.minimum(ySeg * scale, xSeg * (1 + 10**(-_BETA / 20)))
    correlation = np.sum(_unit_rows(xSeg) * _unit_rows(yClipped), axis=2)
    return float(np.mean(correlation))
