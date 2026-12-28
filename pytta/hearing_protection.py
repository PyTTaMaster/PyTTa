# -*- coding: utf-8 -*-
"""
Attenuation of hearing protectors and the level at the protected ear.

A hearing protector is tested by the threshold of hearing of listeners with
and without it (REAT), which gives a mean attenuation and a standard
deviation in each octave band. This module turns those into the numbers on
the label, and uses them to estimate the A-weighted level at the ear:

    * the assumed protection value, APV = mean - alpha x standard
      deviation, of each band;
    * the octave band method, the most accurate: the APV of each band is
      taken from the A-weighted level of the noise in that band;
    * the single number ratings SNR (ISO 4869-2), NRR (EPA) and NRRsf, and
      their use: L'A = LC - SNR, L'A = LC - NRR or LA - (NRR - 7), and
      L'A = LA - NRRsf;
    * the HML method, from the H, M and L values of the label and the
      difference between the C- and the A-weighted levels of the noise.

Sources and limits. ISO 4869-2 and the EPA rule were not at hand. The
procedures were read in Bies, Hansen and Howard (2017), section 2.10, and
in Gerges, Vedsmand and Lester, "Personal measures and hearing
conservation" (in Goelzer, Hansen and Sehrndt, 2001), section 11.3.6. The
reference spectra were rebuilt from what those texts state and reproduce
their numbers: octave bands of equal level from 63 Hz to 8 kHz that add
to 100 dB(C) add to 98.5 dB(A), for the SNR, and bands of 100 dB from
125 Hz to 8 kHz add to 107.9 dB(C), for the NRR. The H, M and L values
need eight reference spectra that are only in the standard, so they are
used here and not computed. The EPA label averages the attenuations at
3150 and 4000 Hz, and at 6300 and 8000 Hz, before the calculation, which
is left to the user.

Available functions:

    >>> pytta.hearing_protection.BANDS
    >>> pytta.hearing_protection.apv(mean, std, performance)
    >>> pytta.hearing_protection.octave_band_method(levels, apv)
    >>> pytta.hearing_protection.snr(mean, std, performance)
    >>> pytta.hearing_protection.nrr(mean, std)
    >>> pytta.hearing_protection.nrr_sf(mean, std)
    >>> pytta.hearing_protection.snr_method(LC, SNR)
    >>> pytta.hearing_protection.hml_method(LA, LC, H, M, L)
    >>> pytta.hearing_protection.nrr_method(level, NRR, weighting)
"""

import numpy as np


__all__ = ['BANDS', 'apv', 'octave_band_method', 'snr', 'nrr', 'nrr_sf',
           'snr_method', 'hml_method', 'nrr_method']

#: Octave bands of the attenuation data, in Hz.
BANDS = np.array([63., 125., 250., 500., 1000., 2000., 4000., 8000.])

_A = np.array([-26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1])
_C = np.array([-0.8, -0.2, 0.0, 0.0, 0.0, -0.2, -0.8, -3.0])

# Multiplier of the standard deviation for a protection performance, in
# percent of the wearers.
_ALPHA = {80: 0.84, 84: 1.0, 98: 2.0}


def _energy_sum(levels):
    return 10 * np.log10(np.sum(10**(0.1 * np.asarray(levels, dtype=float))))


def _bands(values, name):
    # Eight bands from 63 Hz, or seven from 125 Hz: returns the values and
    # the index of their first band.
    values = np.asarray(values, dtype=float)
    if values.shape not in ((8,), (7,)):
        raise ValueError("'%s' must hold the octave bands from 63 Hz or "
                         "from 125 Hz to 8 kHz." % name)
    return values, 8 - values.size


def apv(mean, std, performance=84, alpha=None):
    """
    Assumed protection value of each band, in dB: the mean attenuation
    minus alpha times the standard deviation.

    Parameters (default), (type):
    ------------------------------

        * mean (), (array-like):
            mean attenuation of each band, in dB;

        * std (), (array-like):
            standard deviation of each band, in dB;

        * performance (84), (int):
            protection performance, the percentage of wearers who get at
            least this attenuation: 80 (alpha = 0.84), 84 (alpha = 1) or
            98 (alpha = 2);

        * alpha (None), (float):
            another multiplier, used in place of `performance`;

    Return (type):
    --------------

        * APV (ndarray):
            assumed protection value of each band, in dB.
    """
    if alpha is None:
        if performance not in _ALPHA:
            raise ValueError("'performance' is 80, 84 or 98. For another "
                             "one give 'alpha'.")
        alpha = _ALPHA[performance]
    return np.asarray(mean, dtype=float) - alpha * np.asarray(std,
                                                              dtype=float)


def octave_band_method(levels, APV):
    """
    A-weighted level at the protected ear by the octave band method.

    L'A = 10 lg(sum(10^(0,1 (L_f + A_f - APV_f)))), with the level of the
    noise in each octave band.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            unweighted level of the noise in each octave band, in dB,
            from 63 Hz or from 125 Hz to 8 kHz;

        * APV (), (array-like):
            assumed protection value of the same bands, from `apv`;

    Return (type):
    --------------

        * LA (float):
            A-weighted level at the protected ear, in dB(A).
    """
    levels, first = _bands(levels, 'levels')
    APV, firstAPV = _bands(APV, 'APV')
    if first != firstAPV:
        raise ValueError("'levels' and 'APV' must hold the same bands.")
    return float(_energy_sum(levels + _A[first:] - APV))


def snr(mean, std, performance=84, alpha=None):
    """
    Single number rating SNR of a protector, in dB.

    SNR = 100 - 10 lg(sum(10^(0,1 (L_Af - APV_f)))), where L_Af are the
    A-weighted band levels of a noise with equal levels in the octave
    bands from 63 Hz to 8 kHz that adds to 100 dB(C). Without the 63 Hz
    band the sum starts at 125 Hz.

    Parameters (default), (type):
    ------------------------------

        * mean, std, performance, alpha:
            as in `apv`, for the bands from 63 Hz or from 125 Hz;

    Return (type):
    --------------

        * SNR (float):
            single number rating, in dB.
    """
    values, first = _bands(apv(mean, std, performance, alpha), 'mean')
    band = 100 - _energy_sum(_C)
    return float(100 - _energy_sum(band + _A[first:] - values))


def nrr(mean, std):
    """
    Noise reduction rating NRR of the EPA label, in dB.

    NRR = 107,9 - 3 - 10 lg(sum(10^(0,1 (L_Af - APV_f98)))) from 125 Hz to
    8 kHz, with a pink noise of 100 dB in each octave band, whose
    C-weighted level is 107,9 dB, the mean attenuation minus two standard
    deviations, and 3 dB taken off for the uncertainty of the spectrum.

    Parameters (default), (type):
    ------------------------------

        * mean, std (), (array-like):
            mean attenuation and standard deviation of the seven bands
            from 125 Hz to 8 kHz, in dB;

    Return (type):
    --------------

        * NRR (float):
            noise reduction rating, in dB.
    """
    values = apv(mean, std, 98)
    if values.shape != (7,):
        raise ValueError("The NRR uses the seven bands from 125 Hz to "
                         "8 kHz.")
    return float(_energy_sum(100 + _C[1:]) - 3
                 - _energy_sum(100 + _A[1:] - values))


def nrr_sf(mean, std):
    """
    Subject-fit noise reduction rating NRRsf, in dB: the SNR for a
    protection performance of 84 % less 5 dB, from attenuations measured
    with the protector fitted by the listeners themselves (ANSI S12.6,
    method B). It is taken directly from the A-weighted level of the
    noise: L'A = LA - NRRsf.
    """
    return snr(mean, std, 84) - 5


def snr_method(LC, SNR):
    """
    A-weighted level at the protected ear from the SNR: L'A = LC - SNR,
    with the C-weighted level of the noise.
    """
    return float(LC - SNR)


def hml_method(LA, LC, H, M, L):
    """
    A-weighted level at the protected ear by the HML method.

    With the difference d = LC - LA of the noise, the predicted noise
    level reduction is PNR = M - (H - M) / 4 x (d - 2) for d up to 2 dB
    and PNR = M - (M - L) / 8 x (d - 2) above it, and L'A = LA - PNR.

    Parameters (default), (type):
    ------------------------------

        * LA, LC (), (float):
            A- and C-weighted levels of the noise, in dB;

        * H, M, L (), (float):
            high, medium and low frequency ratings of the protector, in
            dB;

    Return (type):
    --------------

        * LAprotected (float):
            A-weighted level at the protected ear, in dB(A);

        * PNR (float):
            predicted noise level reduction, in dB.
    """
    difference = LC - LA
    if difference <= 2:
        PNR = M - (H - M) / 4 * (difference - 2)
    else:
        PNR = M - (M - L) / 8 * (difference - 2)
    return float(LA - PNR), float(PNR)


def nrr_method(level, NRR, weighting='C'):
    """
    A-weighted level at the protected ear from the NRR: LC - NRR with the
    C-weighted level of the noise, or LA - (NRR - 7) with the A-weighted
    level (`weighting='A'`).
    """
    if weighting == 'C':
        return float(level - NRR)
    if weighting == 'A':
        return float(level - (NRR - 7))
    raise ValueError("'weighting' is 'C' or 'A'.")
