"""
Tests for pytta.speechtest. Each test pins one rule.
"""
import os
import sys
import types
import unittest
from unittest import mock

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

from pytta import speechtest

FS = 16000


def rms(x):
    return np.sqrt(np.mean(x**2))


def material():
    # Three "sentences" of noise with the tilt of speech, and a text.
    rng = np.random.default_rng(0)
    return [(ss.lfilter([1.], [1., -0.9], rng.standard_normal(FS)),
             text) for text in ('one two three four five',
                                'the cat sat on mats',
                                'we like to hear sound')]


class TestSpeechTest(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_noise_has_the_spectrum_and_the_level_of_the_speech(self):
        speech = np.concatenate([samples for samples, _ in material()])
        noise = speechtest.speech_shaped_noise(speech, 4 * FS, seed=1)
        self.assertEqual(noise.size, 4 * FS)
        self.assertAlmostEqual(rms(noise), rms(speech), delta=1e-9)
        f, speechPower = ss.welch(speech, FS, nperseg=1024)
        _, noisePower = ss.welch(noise, FS, nperseg=1024)
        inside = (f > 100) & (f < 7000)
        np.testing.assert_allclose(
            10 * np.log10(noisePower[inside] / speechPower[inside]), 0.,
            atol=2.5)

    def test_mix_sets_the_ratio_and_keeps_the_noise(self):
        rng = np.random.default_rng(2)
        speech, noise = rng.standard_normal(FS), 0.1 * rng.standard_normal(FS)
        mixed = speechtest.mix(speech, noise, -6.)
        part = mixed - noise
        self.assertAlmostEqual(
            20 * np.log10(rms(part) / rms(noise)), -6., places=6)

    def test_steps_of_the_procedure(self):
        # Right, right, wrong, right, wrong from 0 dB: 4 dB steps down
        # to the first reversal, then 2 dB steps.
        procedure = speechtest.AdaptiveSRT(5)
        for score in (1., 0.6, 0.2, 0.8, 0.4):
            procedure.answer(score)
        self.assertEqual(procedure.track, [0., -4., -8., -6., -8.])
        self.assertEqual(procedure.snr, -6.)
        # Mean of the ratios from the reversal on, with the next one.
        self.assertAlmostEqual(procedure.result(), (-8 - 6 - 8 - 6) / 4)
        self.assertTrue(procedure.finished)
        with self.assertRaises(RuntimeError):
            procedure.answer(1.)

    def test_procedure_converges_on_the_threshold_of_the_listener(self):
        found = []
        for seed in range(200):
            listener = speechtest.simulated_listener(-7., 0.15, seed=seed)
            procedure = speechtest.AdaptiveSRT(20)
            while not procedure.finished:
                procedure.answer(listener(procedure.snr))
            found.append(procedure.result())
        self.assertAlmostEqual(np.mean(found), -7., delta=0.5)
        self.assertLess(np.std(found), 1.5)

    def test_window_runs_a_test_with_given_sentences(self):
        played = []
        fake = types.SimpleNamespace(
            play=lambda samples, rate: played.append((samples, rate)))
        test = speechtest.SpeechTest(material(), FS, show=False)
        self.assertEqual(sorted(str(key) for key in test.buttons),
                         ['0', '1', '2', '3', '4', '5', 'play'])
        with mock.patch.dict(sys.modules, {'sounddevice': fake}):
            test.play()
        # Half a second of noise before and after the sentence.
        self.assertEqual(played[0][0].size, 2 * FS)
        self.assertEqual(played[0][1], FS)
        for words in (5, 4, 1):
            test.score(words)
        self.assertEqual(test.procedure.track, [0., -4., -8.])
        self.assertIsNone(test.current())
        self.assertIn('SRT', test._text.get_text())

    def test_panel_shows_how_the_result_spreads(self):
        panel = speechtest.SpeechTestPanel(show=False)
        self.assertAlmostEqual(panel.mean, -7., delta=0.5)
        steep = panel.spread
        panel.set(slope=5.)
        self.assertGreater(panel.spread, 1.5 * steep)


if __name__ == '__main__':
    unittest.main()
