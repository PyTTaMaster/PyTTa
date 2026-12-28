"""
Tests for pytta.edu.synthesis, the synthesis methods and the effects.
Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss
from scipy import special

from pytta.edu import synthesis

FS = 44100


def line(signal, frequency):
    # Amplitude of the component at a frequency that fits whole periods.
    return np.abs(np.fft.rfft(signal))[int(round(frequency * signal.size
                                                 / FS))] * 2 / signal.size


class TestSynthesis(unittest.TestCase):

    def test_fm_sidebands_follow_the_bessel_functions(self):
        # Carrier 1000 Hz, modulator 100 Hz, index 2: the component at
        # 1000 + n 100 Hz has the amplitude |J_n(2)|.
        tone = synthesis.fm(1000., 100., 2.)
        for n in range(0, 5):
            self.assertAlmostEqual(line(tone, 1000. + 100. * n),
                                   abs(special.jv(n, 2.)), places=4)
            self.assertAlmostEqual(line(tone, 1000. - 100. * n),
                                   abs(special.jv(n, 2.)), places=4)

    def test_additive_puts_each_harmonic_where_it_is_asked(self):
        tone = synthesis.additive(200., [1., 0., 0.5])
        self.assertAlmostEqual(line(tone, 200.), 1., places=6)
        self.assertAlmostEqual(line(tone, 400.), 0., places=6)
        self.assertAlmostEqual(line(tone, 600.), 0.5, places=6)

    def test_plucked_string_has_the_pitch_of_its_delay_line(self):
        # 220 Hz: N = round(44100 / 220 - 0.5) = 200 samples, and the
        # pitch is 44100 / 200.5 = 219.95 Hz. The sound dies away.
        tone = synthesis.karplus_strong(220., 1.)
        spectrum = np.abs(np.fft.rfft(tone * np.hanning(tone.size), 2 ** 19))
        peak = np.argmax(spectrum[:4000]) * FS / 2 ** 19
        self.assertAlmostEqual(peak, FS / 200.5, delta=0.2)
        self.assertLess(np.std(tone[-4410:]), 0.5 * np.std(tone[:4410]))

    def test_comb_gain_gives_the_reverberation_time(self):
        # The response to a click falls 60 dB in T60.
        click = np.zeros(1000)
        click[0] = 1.
        tail = synthesis.schroeder_reverb(click, FS, T60=1.0, mix=1.)
        energy = np.cumsum(tail[::-1] ** 2)[::-1]
        level = 10 * np.log10(energy / energy[0])
        time = np.arange(level.size) / FS
        inside = (level <= -5) & (level >= -35)
        slope = np.polyfit(time[inside], level[inside], 1)[0]
        self.assertAlmostEqual(-60 / slope, 1.0, delta=0.1)

    def test_equalizer_gain_at_its_frequency(self):
        # +9 dB at 1 kHz, and nothing an octave and more away.
        b, a = synthesis.peaking_coefficients(FS, 1000., 9., Q=2.)
        _, response = ss.freqz(b, a, [100., 1000., 10000.], fs=FS)
        level = 20 * np.log10(np.abs(response))
        self.assertAlmostEqual(level[1], 9., places=6)
        self.assertAlmostEqual(level[0], 0., delta=0.1)
        self.assertAlmostEqual(level[2], 0., delta=0.1)

    def test_compressor_follows_its_ratio_above_the_threshold(self):
        # A sine of -8 dB, 12 dB over a threshold of -20 dB, with a ratio
        # of 4: the gain would settle at -12 (1 - 1/4) = -9 dB for the
        # peak, and settles at -8.4 dB because the follower stays a little
        # under it. Below the threshold nothing changes.
        time = np.arange(FS) / FS
        loud = 10 ** (-8 / 20) * np.sin(2 * np.pi * 1000 * time)
        _, gain = synthesis.compressor(loud, FS, -20., 4.)
        self.assertAlmostEqual(np.median(gain[FS // 2:]), -9., delta=0.7)
        quiet = 10 ** (-30 / 20) * np.sin(2 * np.pi * 1000 * time)
        out, gain = synthesis.compressor(quiet, FS, -20., 4.)
        np.testing.assert_array_equal(out, quiet)

    def test_demonstrations(self):
        demo = synthesis.SynthDemo(show=False)
        for method in ('FM', 'additive', 'plucked string'):
            demo.set('method', method)
            tone, rate = demo.sound()
            self.assertEqual(rate, FS)
            self.assertAlmostEqual(np.max(np.abs(tone)), 0.5)
        demo.close()
        demo = synthesis.EffectsDemo(show=False)
        dry = demo._dry.size
        self.assertGreater(demo.sound()[0].size, dry)
        demo.set(effect='compressor', threshold=-40., ratio=10.)
        self.assertLess(np.std(demo.sound()[0]), 0.6 * np.std(demo._dry))
        demo.set('effect', 'none')
        np.testing.assert_array_equal(demo.sound()[0], demo._dry)
        demo.close()


if __name__ == '__main__':
    unittest.main()
