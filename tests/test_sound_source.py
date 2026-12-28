"""
Tests for the choice of signal and the loading of a WAV file in the
windows that work on a sound. Each test pins one rule.
"""
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss
from scipy.io import wavfile

from pytta import (audiometry, binaural, crossover, features, stage,
                   transforms)
from pytta.apps import analyzer
from pytta.edu._demo import SIGNALS, read_sound, sample_signal


def level(x):
    return 10 * np.log10(np.mean(np.asarray(x, dtype=float)**2))


class TestSoundSource(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        time = np.arange(22050) / 22050.
        # A stereo file of a 3 kHz tone at half of full scale on the
        # left and silence on the right, in 16 bits.
        self.tone = os.path.join(self.folder.name, 'tone.wav')
        stereo = np.column_stack([0.5 * np.sin(2 * np.pi * 3000. * time),
                                  np.zeros(time.size)])
        wavfile.write(self.tone, 22050, (32767 * stereo).astype(np.int16))
        # An impulse response: 1, then 0.1 at 50 ms and 0.05 at 300 ms.
        self.response = os.path.join(self.folder.name, 'ir.wav')
        ir = np.zeros(22050, dtype=np.float32)
        ir[100], ir[100 + 1102], ir[100 + 6615] = 1., 0.1, 0.05
        wavfile.write(self.response, 22050, ir)

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        self.folder.cleanup()

    def test_signals_to_choose_from(self):
        for kind in SIGNALS[:-1]:
            x = sample_signal(kind, 16000, 2.)
            self.assertEqual(x.size, 32000, kind)
            self.assertAlmostEqual(np.max(np.abs(x)), 1., msg=kind)
        # Pink noise has the same power in each octave; white has 3 dB
        # more in each.
        f, power = ss.welch(sample_signal('pink noise', 16000, 4.), 16000,
                            nperseg=2048)
        octaves = [np.sum(power[(f >= low) & (f < 2 * low)])
                   for low in (250., 500., 1000., 2000.)]
        np.testing.assert_allclose(10 * np.log10(octaves / octaves[0]), 0.,
                                   atol=1.5)
        with self.assertRaises(ValueError):
            sample_signal('file', 16000)

    def test_wav_is_read_as_one_channel_at_the_rate_asked(self):
        samples, rate = read_sound(self.tone)
        self.assertEqual((samples.size, rate), (22050, 22050))
        # The mean of the two channels: a quarter of full scale.
        self.assertAlmostEqual(np.max(np.abs(samples)), 0.25, delta=0.001)
        samples, rate = read_sound(self.tone, 44100)
        self.assertEqual((samples.size, rate), (44100, 44100))
        f, power = ss.welch(samples, 44100, nperseg=4096)
        self.assertAlmostEqual(f[np.argmax(power)], 3000., delta=11.)

    def test_binaural_window_plays_what_is_chosen_or_loaded(self):
        panel = binaural.BinauralPanel(show=False, azimuth=60.)
        self.assertEqual(panel.values['signal'], 'noise burst')
        for kind in SIGNALS[:-1]:
            panel.set(signal=kind)
            stereo, rate = panel.sound()
            self.assertEqual((stereo.shape[1], rate), (2, 44100), kind)
            # A source on the right is louder in the right ear.
            self.assertGreater(level(stereo[:, 1]), level(stereo[:, 0]),
                               kind)
        # With 'file' chosen and nothing loaded, it is the noise burst.
        panel.set(signal='file')
        self.assertEqual(panel.sound()[0].shape[1], 2)
        panel.load_sound(self.tone)
        self.assertEqual(panel.values['signal'], 'file')
        stereo, _ = panel.sound()
        f, power = ss.welch(stereo[:, 1], 44100, nperseg=4096)
        self.assertAlmostEqual(f[np.argmax(power)], 3000., delta=11.)
        # At 3 kHz the head shadows the far ear by several decibels.
        self.assertGreater(level(stereo[:, 1]) - level(stereo[:, 0]), 5.)

    def test_load_button_reports_a_file_that_is_not_there(self):
        panel = binaural.BinauralPanel(show=False)
        panel._soundBox.set_val(os.path.join(self.folder.name, 'no.wav'))
        panel._load_clicked()
        self.assertIn('could not load', panel.message)
        panel._soundBox.set_val(self.tone)
        panel._load_clicked()
        self.assertIn('loaded', panel.message)
        self.assertEqual(panel.values['signal'], 'file')
        # The file row is not taken for a plot.
        self.assertNotIn(panel._soundBox.ax, panel._plot_axes())

    def test_transforms_and_features_take_the_file(self):
        panel = transforms.TransformsPanel(show=False, transform='Fourier')
        panel.load_sound(self.tone)
        frequency = np.fft.rfftfreq(panel.numSamples, 1 / panel.samplingRate)
        self.assertAlmostEqual(frequency[np.argmax(panel.result)], 3000.,
                               delta=4.)
        other = features.FeaturesPanel(show=False)
        self.assertEqual(other.values['signal'], 'melody')
        self.assertEqual(other.starts.size, 8)
        other.set(signal='clicks', feature='onsets')
        # Four clicks per second for two seconds, the first at the
        # very start, where no block is centred.
        self.assertGreaterEqual(other.result.size, 6)
        other.load_sound(self.tone)
        other.set(feature='mel spectrogram')
        self.assertEqual(other.starts.size, 0)
        self.assertEqual(other.sound()[0].size, 16000)

    def test_crossover_is_heard_through_each_branch(self):
        panel = crossover.CrossoverPanel(show=False, frequency=1000.)
        self.assertEqual(panel.values['signal'], 'pink noise')
        played = {}
        for branch in ('sum', 'woofer', 'tweeter'):
            panel.set(listen=branch)
            played[branch], rate = panel.sound()
        self.assertEqual(rate, 48000)
        # What the two branches play adds to what the sum plays.
        np.testing.assert_allclose(played['woofer'] + played['tweeter'],
                                   played['sum'], atol=1e-12)
        f, low = ss.welch(played['woofer'], rate, nperseg=4096)
        _, high = ss.welch(played['tweeter'], rate, nperseg=4096)
        self.assertGreater(low[f < 300].sum(), 100 * high[f < 300].sum())
        self.assertGreater(high[f > 4000].sum(), 100 * low[f > 4000].sum())
        # A 3 kHz tone from a file is in the tweeter, not in the woofer.
        panel.load_sound(self.tone)
        panel.set(listen='woofer')
        woofer = level(panel.sound()[0])
        panel.set(listen='tweeter')
        self.assertGreater(level(panel.sound()[0]), woofer + 30.)

    def test_audiogram_is_heard(self):
        panel = audiometry.AudiometryPanel(show=False, spread=0.)
        panel.load_sound(self.tone)
        normal = level(panel.sound()[0])
        panel.set(hearing='sloping, as with age')
        # 45 dB HL at 3 kHz against 5 dB HL: 40 dB less of the tone.
        self.assertAlmostEqual(normal - level(panel.sound()[0]), 40.,
                               delta=2.)
        panel.set(signal='speech-like')
        self.assertEqual(panel.sound()[1], 32000)

    def test_stage_support_of_a_measured_response(self):
        panel = stage.StagePanel(show=False)
        model = dict(panel.result)
        panel.load_sound(self.response)
        self.assertEqual(panel.values['response'], 'measured file')
        self.assertAlmostEqual(panel.result['early'], -20., delta=0.05)
        self.assertAlmostEqual(panel.result['late'], -26.02, delta=0.05)
        panel.set(response='model')
        self.assertAlmostEqual(panel.result['early'], model['early'])

    def test_analyzer_takes_a_file_in_place_of_the_sound_card(self):
        window = analyzer.Analyzer(22050, 2048, show=False)
        window.load_file(self.tone)
        self.assertIn('file', window.figure._suptitle.get_text())
        for _ in range(30):
            window._tick()
        # A quarter of full scale: -12.04 dB, at 3 kHz. The file is
        # played around, so more blocks than it holds are read.
        self.assertAlmostEqual(window.level, -12.04, delta=0.3)
        self.assertAlmostEqual(window.frequency[np.argmax(window.spectrum)],
                               3000., delta=11.)
        window._fileBox.set_val('nothing.wav')
        window._load_clicked()
        self.assertIn('could not load', window.message)


if __name__ == '__main__':
    unittest.main()
