"""
Tests for pytta.gammatone. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import gammatone

FS = 16000


class TestGammatone(unittest.TestCase):

    def test_erb_and_erb_rate(self):
        # 24,7 + 108 = 132,7 Hz at 1 kHz, and 21,4 lg(5,37) = 15,62.
        self.assertAlmostEqual(float(gammatone.erb(1000.)), 132.7)
        self.assertAlmostEqual(float(gammatone.erb_number(1000.)), 15.62,
                               places=2)
        np.testing.assert_allclose(
            gammatone.erb_number_to_frequency(
                gammatone.erb_number([100., 4000.])), [100., 4000.])

    def test_centres_are_one_filter_width_apart(self):
        frequency = gammatone.centre_frequencies(100., 8000.)
        self.assertEqual(frequency.size, 30)
        self.assertAlmostEqual(frequency[0], 100.)
        np.testing.assert_allclose(np.diff(gammatone.erb_number(frequency)),
                                   1.)
        self.assertEqual(
            gammatone.centre_frequencies(100., 8000., density=2.).size, 60)

    def test_filter_has_unit_gain_and_the_width_of_the_auditory_filter(self):
        # With b = 1,019 ERB, the equivalent rectangular bandwidth of
        # the filter of order 4 is the ERB.
        for centre in (250., 1000., 4000.):
            g = gammatone.impulse_response(centre, FS)
            power = np.abs(np.fft.rfft(g, 2**18))**2
            frequency = np.fft.rfftfreq(2**18, 1 / FS)
            peak = np.max(power)
            self.assertAlmostEqual(peak, 1., delta=0.01)
            self.assertAlmostEqual(frequency[np.argmax(power)], centre,
                                   delta=0.02 * centre)
            width = np.sum(power) * frequency[1] / peak
            self.assertAlmostEqual(width, float(gammatone.erb(centre)),
                                   delta=0.02 * gammatone.erb(centre))

    def test_tone_excites_the_filter_at_its_frequency(self):
        time = np.arange(FS) / FS
        tone = np.sqrt(2) * np.sin(2 * np.pi * 1000. * time)
        # A bank with one filter centred on the tone, ten widths above
        # its lowest: that filter gives the level of the tone, 0 dB, and
        # its neighbours, one width away, about 10 dB less.
        lowest = float(gammatone.erb_number_to_frequency(
            gammatone.erb_number(1000.) - 10))
        frequency, level = gammatone.excitation_pattern(
            tone, FS, minFreq=lowest, reference=1.)
        self.assertAlmostEqual(frequency[10], 1000.)
        self.assertEqual(int(np.argmax(level)), 10)
        self.assertAlmostEqual(level[10], 0., delta=0.1)
        self.assertTrue(-13. < level[11] - level[10] < -8.)
        frequency, bands = gammatone.filterbank(tone, FS)
        self.assertEqual(bands.shape, (FS, frequency.size))

    def test_white_noise_rises_with_the_width_of_the_filters(self):
        # The level in each band follows 10 lg(ERB).
        rng = np.random.default_rng(0)
        frequency, level = gammatone.excitation_pattern(
            rng.standard_normal(20 * FS), FS, minFreq=200., maxFreq=6000.)
        expected = 10 * np.log10(gammatone.erb(frequency))
        np.testing.assert_allclose(level - level[0],
                                   expected - expected[0], atol=0.6)


if __name__ == '__main__':
    unittest.main()
