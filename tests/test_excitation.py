"""
Tests for pytta.excitation: multitones with the phases of Schroeder (1970)
and noise with a prescribed spectrum and crest factor. Each test pins one
rule.
"""
import unittest

import numpy as np

from pytta import excitation

FS = 48000


def band_level(x, centre):
    freq = np.fft.rfftfreq(x.size, 1 / FS)
    power = np.abs(np.fft.rfft(x)) ** 2
    inside = (freq >= centre * 2 ** (-1 / 6)) & (freq < centre * 2 ** (1 / 6))
    return 10 * np.log10(np.sum(power[inside]))


class TestExcitation(unittest.TestCase):

    def test_schroeder_phases_of_a_flat_spectrum(self):
        # Equal powers: phi_n = -pi n (n - 1) / N.
        n = np.arange(1, 9)
        np.testing.assert_allclose(excitation.schroeder_phases(np.ones(8)),
                                   -np.pi * n * (n - 1) / 8)

    def test_multitone_has_a_low_crest_factor_and_the_amplitudes_asked(self):
        # 64 harmonics of 100 Hz: 21 dB with equal phases and 9 to 11 dB
        # with random ones, against less than 5 dB here. With amplitudes
        # falling as f^(-1/2) it stays below 6 dB, and each component
        # keeps its amplitude.
        freq = 100. * np.arange(1, 65)
        flat = excitation.low_crest_multitone(freq, samplingRate=FS)
        self.assertLess(excitation.crest_factor(flat), 5.)
        amplitudes = 1 / np.sqrt(freq)
        sloped = excitation.low_crest_multitone(freq, amplitudes,
                                                samplingRate=FS)
        self.assertLess(excitation.crest_factor(sloped), 6.)
        spectrum = np.abs(np.fft.rfft(np.array(sloped.timeSignal[:, 0],
                                               dtype=float))) * 2 / FS
        np.testing.assert_allclose(spectrum[freq.astype(int)], amplitudes,
                                   rtol=1e-4)

    def test_noise_follows_the_spectrum_at_any_crest_factor(self):
        # -3 dB per octave is pink noise, with the same level in every
        # one-third octave band. Gaussian noise of 5 s has some 14 dB of
        # crest factor. Brought to 6 dB, the bands are still equal within
        # 0.1 dB and the rms value is still 1.
        bands = 1000 * 2. ** (np.arange(-15, 13) / 3)
        levels = -10 * np.log10(bands / 1000)
        for target in (None, 6.):
            noise = excitation.shaped_noise(bands, levels, target,
                                            samplingRate=FS, seed=1)
            x = np.array(noise.timeSignal[:, 0], dtype=float)
            crest = excitation.crest_factor(noise)
            print(f'\n  target {target}: crest factor {crest:.2f} dB')
            if target is None:
                self.assertGreater(crest, 12.)
            else:
                self.assertAlmostEqual(crest, target, delta=0.15)
            level = [band_level(x, f) for f in (63., 250., 1000., 4000.,
                                                12500.)]
            self.assertLess(np.ptp(level), 0.1)
            self.assertAlmostEqual(np.sqrt(np.mean(x ** 2)), 1., places=4)

    def test_crest_factor_of_a_sine(self):
        t = np.arange(FS) / FS
        self.assertAlmostEqual(
            excitation.crest_factor(np.sin(2 * np.pi * 1000 * t)), 3.0103,
            places=3)


if __name__ == '__main__':
    unittest.main()
