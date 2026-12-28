"""
Tests for pytta.voice and for the voice editor of pytta.apps.voicelab.

The sound is a synthetic vowel: glottal pulses near 120 Hz, with a jitter
and a shimmer drawn from a seeded generator, through four resonances at
700, 1200, 2600 and 3500 Hz. Where the Praat bindings (parselmouth) are
installed, the measures are also compared with that program. Each test
pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

import pytta
from pytta import voice

try:
    import parselmouth
    from parselmouth.praat import call
except ImportError:  # pragma: no cover
    parselmouth = None

FS = 44100


def vowel(jitter=0.01, shimmer=0.03):
    rng = np.random.default_rng(0)
    periods = (1 + jitter * rng.standard_normal(200)) / 120.
    times = np.cumsum(periods)
    times = times[times < 0.98]
    source = np.zeros(FS)
    amplitudes = 1 + shimmer * rng.standard_normal(times.size)
    for time, amplitude in zip(times, amplitudes):
        index = int(time * FS)
        fraction = time * FS - index
        source[index] += amplitude * (1 - fraction)
        source[index + 1] += amplitude * fraction
    x = source
    for frequency, bandwidth in ((700, 80), (1200, 90), (2600, 120),
                                 (3500, 150)):
        radius = np.exp(-np.pi * bandwidth / FS)
        angle = 2 * np.pi * frequency / FS
        x = ss.lfilter([1 - 2 * radius * np.cos(angle) + radius ** 2],
                       [1, -2 * radius * np.cos(angle), radius ** 2], x)
    return 0.5 * x / np.max(np.abs(x))


TIME = np.arange(FS) / FS


class TestVoice(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.x = vowel()
        cls.report = voice.report(cls.x, FS)

    def test_pitch_of_a_tone_and_of_what_has_none(self):
        # A sine of 200 Hz is 200 Hz in every frame, noise has no pitch,
        # and half a second of silence before a tone is unvoiced.
        _, frequency, _ = voice.pitch(np.sin(2 * np.pi * 200 * TIME), FS)
        np.testing.assert_allclose(frequency, 200., atol=0.01)
        noise = 0.01 * np.random.default_rng(0).standard_normal(FS)
        self.assertFalse(np.any(np.isfinite(voice.pitch(noise, FS)[1])))
        half = np.r_[np.zeros(FS // 2),
                     np.sin(2 * np.pi * 200 * TIME[:FS // 2])]
        times, frequency, _ = voice.pitch(half, FS)
        self.assertGreaterEqual(times[np.isfinite(frequency)][0], 0.49)

    def test_intensity_of_one_pascal(self):
        # 1 Pa rms is 93.98 dB re 20 uPa.
        _, level = voice.intensity(np.sqrt(2) * np.sin(2 * np.pi * 200
                                                       * TIME), FS)
        np.testing.assert_allclose(level, 93.98, atol=0.01)

    def test_harmonicity_is_the_ratio_of_harmonics_to_noise(self):
        # Ten harmonics of 150 Hz with white noise 10 dB below them.
        harmonics = sum(np.sin(2 * np.pi * 150 * k * TIME) / k
                        for k in range(1, 11))
        noise = np.random.default_rng(0).standard_normal(FS)
        noise *= np.sqrt(np.mean(harmonics ** 2) / np.mean(noise ** 2)) \
            * 10 ** (-10 / 20)
        _, hnr = voice.harmonicity(harmonics + noise, FS)
        self.assertAlmostEqual(np.nanmean(hnr), 10., delta=0.5)

    def test_formants_are_the_resonances_of_the_vowel(self):
        # The first two formants, where the vowel has its resonances.
        np.testing.assert_allclose(self.report['formants'][:2],
                                   [700., 1200.], rtol=0.05)

    def test_jitter_and_shimmer_of_alternating_periods(self):
        # Periods that alternate between T (1 + e) and T (1 - e) have a
        # local jitter of 2 e and a rap of 4 e / 3. With no change from
        # one period to the next both are zero.
        e = 0.02
        periods = 0.008 * (1 + e * (-1) ** np.arange(60))
        result = voice.jitter(np.r_[0., np.cumsum(periods)])
        self.assertAlmostEqual(result['local'], 2 * e, places=6)
        self.assertAlmostEqual(result['rap'], 4 * e / 3, places=6)
        self.assertAlmostEqual(result['ddp'], 4 * e, places=6)
        steady = voice.jitter(0.008 * np.arange(60))
        self.assertAlmostEqual(steady['local'], 0., places=9)

    def test_report_of_the_vowel(self):
        # About 120 Hz, all voiced, one pulse in each period, and a
        # jitter near the 1 % put in the pulses.
        report = self.report
        self.assertAlmostEqual(report['pitch']['median'], 120., delta=0.5)
        self.assertEqual(report['unvoiced'], 0.)
        self.assertAlmostEqual(report['numPulses'], 117, delta=2)
        self.assertAlmostEqual(report['jitter']['local'], 0.0107,
                               delta=0.003)
        clean = voice.report(vowel(jitter=0., shimmer=0.), FS)
        self.assertLess(clean['jitter']['local'], 0.0005)
        self.assertLess(clean['shimmer']['local'], 0.002)

    @unittest.skipIf(parselmouth is None, 'parselmouth is not installed')
    def test_agrees_with_praat(self):
        sound = parselmouth.Sound(self.x, FS)
        _, frequency, _ = voice.pitch(self.x, FS)
        np.testing.assert_allclose(
            frequency, sound.to_pitch().selected_array['frequency'],
            atol=0.05)
        points = call(sound, 'To PointProcess (periodic, cc)', 75, 600)
        limits = (0, 0, 0.0001, 0.02, 1.3)
        report = self.report
        for key, name in (('local', 'local'), ('rap', 'rap'),
                          ('ppq5', 'ppq5')):
            self.assertAlmostEqual(
                report['jitter'][key],
                call(points, 'Get jitter (%s)' % name, *limits),
                delta=0.0003)
        for key, name in (('local', 'local'), ('apq3', 'apq3'),
                          ('apq5', 'apq5')):
            self.assertAlmostEqual(
                report['shimmer'][key],
                call([sound, points], 'Get shimmer (%s)' % name,
                     *limits, 1.6), delta=0.001)
        self.assertAlmostEqual(
            report['hnr'],
            call(sound.to_harmonicity_cc(), 'Get mean', 0, 0), delta=0.3)
        praatFormants = sound.to_formant_burg()
        for number in (1, 2, 3, 4):
            self.assertAlmostEqual(
                report['formants'][number - 1],
                call(praatFormants, 'Get mean', number, 0, 0, 'hertz'),
                delta=5.)
        _, level = voice.intensity(self.x, FS)
        self.assertAlmostEqual(
            10 * np.log10(np.mean(10 ** (level / 10))),
            call(sound.to_intensity(), 'Get mean', 0, 0, 'energy'),
            delta=0.01)


class TestVoiceEditor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.editor = pytta.apps.voicelab.VoiceEditor(vowel(), FS,
                                                     show=False)

    @classmethod
    def tearDownClass(cls):
        import matplotlib.pyplot as plt
        plt.close(cls.editor.figure)

    def test_cursor_gives_the_values_at_an_instant(self):
        values = self.editor.cursor(0.5)
        self.assertAlmostEqual(values['pitch'], 120., delta=2.)
        self.assertAlmostEqual(values['formants'][0], 700., delta=50.)
        self.assertIn('pitch', self.editor._status.get_text())

    def test_selection_zoom_and_report(self):
        editor = self.editor
        editor.select(0.2, 0.8)
        self.assertEqual(editor.selection, (0.2, 0.8))
        editor.zoom_selection()
        np.testing.assert_allclose(editor.view, (0.2, 0.8))
        editor.zoom_out()
        np.testing.assert_allclose(editor.view, (0., 1.))
        report = editor.report()
        self.assertAlmostEqual(report['duration'], 0.6)
        self.assertIn('Jitter', editor._reportText.get_text())
        editor.select()
        self.assertIsNone(editor.selection)
        editor.zoom_all()

    def test_mouse_and_keys_drive_the_same_actions(self):
        # A drag over the spectrogram selects, a click puts the cursor,
        # and the keys zoom to the selection and back.
        from matplotlib.backend_bases import KeyEvent, MouseEvent
        editor = self.editor
        canvas = editor.figure.canvas
        canvas.draw()

        def mouse(name, time):
            x, _ = editor.spectrumAxes.transData.transform((time, 0))
            _, y = editor.spectrumAxes.transAxes.transform((0, 0.5))
            canvas.callbacks.process(name, MouseEvent(name, canvas, x, y,
                                                      button=1))

        mouse('button_press_event', 0.3)
        mouse('motion_notify_event', 0.5)
        mouse('motion_notify_event', 0.7)
        mouse('button_release_event', 0.7)
        np.testing.assert_allclose(editor.selection, (0.3, 0.7), atol=0.005)
        mouse('button_press_event', 0.4)
        mouse('button_release_event', 0.4)
        self.assertAlmostEqual(editor._cursor, 0.4, delta=0.005)
        for key, view in (('n', (0.3, 0.7)), ('a', (0., 1.))):
            canvas.callbacks.process(
                'key_press_event', KeyEvent('key_press_event', canvas, key))
            np.testing.assert_allclose(editor.view, view, atol=0.005)
        editor.select()

    def test_layers_can_be_hidden(self):
        self.editor.show('Formants', False)
        self.assertFalse(self.editor.is_shown('Formants'))
        self.assertEqual(self.editor._checks.get_status()[1], False)
        self.editor.show('Formants', True)
        self.assertTrue(self.editor.is_shown('Formants'))
        with self.assertRaises(ValueError):
            self.editor.show('Spectrum')


if __name__ == '__main__':
    unittest.main()
