"""
Tests for pytta.features. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import features

FS = 16000


class TestFeatures(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_mel_scale(self):
        # 1 kHz is 1000 mel, and the scale inverts.
        self.assertAlmostEqual(float(features.hz_to_mel(1000.)), 1000.,
                               delta=0.05)
        np.testing.assert_allclose(features.mel_to_hz(
            features.hz_to_mel([100., 4000.])), [100., 4000.])

    def test_filters_are_triangles_that_add_to_one(self):
        weights, centres = features.mel_filterbank(20, 2048, FS)
        self.assertEqual(weights.shape, (20, 1025))
        frequency = np.fft.rfftfreq(2048, 1 / FS)
        inside = (frequency >= centres[0]) & (frequency <= centres[-1])
        np.testing.assert_allclose(np.sum(weights, axis=0)[inside], 1.)
        # Evenly spaced in mel, so wider and wider in hertz.
        np.testing.assert_allclose(np.diff(features.hz_to_mel(centres)),
                                   np.diff(features.hz_to_mel(centres))[0])
        self.assertGreater(centres[-1] - centres[-2],
                           5 * (centres[1] - centres[0]))

    def test_tone_lights_the_band_of_its_frequency(self):
        time = np.arange(FS) / FS
        _, centres, energy = features.mel_spectrogram(
            np.sin(2 * np.pi * 1000. * time), FS)
        band = np.argmax(np.mean(energy, axis=1))
        self.assertEqual(band, np.argmin(np.abs(centres - 1000.)))

    def test_gain_moves_only_the_first_mfcc(self):
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(FS)
        _, quiet = features.mfcc(noise, FS)
        _, loud = features.mfcc(10 * noise, FS)
        self.assertEqual(quiet.shape[0], 13)
        np.testing.assert_allclose(loud[1:], quiet[1:], atol=1e-8)
        # 20 dB in 40 bands: ln(100) x 40^(1/2).
        np.testing.assert_allclose(loud[0] - quiet[0],
                                   np.log(100.) * np.sqrt(40.))

    def test_onsets_of_a_run_of_notes(self):
        panel = features.FeaturesPanel(show=False, feature='onsets')
        self.assertEqual(panel.result.size, panel.starts.size)
        np.testing.assert_allclose(panel.result, panel.starts, atol=0.02)
        panel.set(tempo=2.)
        np.testing.assert_allclose(panel.result, panel.starts, atol=0.02)
        for kind in ('mel spectrogram', 'MFCC'):
            panel.set(feature=kind)
            self.assertTrue(np.all(np.isfinite(panel.result)))


if __name__ == '__main__':
    unittest.main()
