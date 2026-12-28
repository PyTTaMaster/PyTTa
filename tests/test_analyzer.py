"""
Tests for pytta.apps.analyzer, fed block by block without a sound card.
Each test pins one rule.
"""
import os
import sys
import types
import unittest
from unittest import mock

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.apps import analyzer

FS, SIZE = 32768, 4096


def tone(frequency, amplitude, block):
    time = (block * SIZE + np.arange(SIZE)) / FS
    return amplitude * np.sin(2 * np.pi * frequency * time)


def fed(blocks=20, frequency=1000., amplitude=0.5, **options):
    window = analyzer.Analyzer(FS, SIZE, show=False, **options)
    for block in range(blocks):
        window.update(tone(frequency, amplitude, block), redraw=False)
    return window


class TestAnalyzer(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_tone_reads_its_level_at_its_frequency(self):
        # Half of the full scale: -6.02 dB, in the spectrum summed
        # around the tone, in the running level, in the equivalent
        # level and as the peak.
        window = fed()
        line = np.argmax(window.spectrum)
        self.assertAlmostEqual(window.frequency[line], 1000., delta=FS / SIZE)
        self.assertAlmostEqual(window.level, -6.02, delta=0.05)
        self.assertAlmostEqual(window.equivalentLevel, -6.02, delta=0.05)
        self.assertAlmostEqual(window.peakLevel, -6.02, delta=0.05)
        # With a calibration, the same tone reads that much more.
        self.assertAlmostEqual(fed(calibration=114.).level, 107.98,
                               delta=0.05)

    def test_third_octave_band_holds_the_tone(self):
        window = fed()
        band = np.argmax(window.bands)
        self.assertAlmostEqual(window.centres[band], 1000.)
        self.assertAlmostEqual(window.bands[band], -6.02, delta=0.05)
        centres, levels = analyzer.third_octave_levels(
            np.arange(0., 5000., 1.), np.ones(5000))
        # A flat spectrum of 1 per hertz: each band reads its width.
        self.assertAlmostEqual(levels[centres == 1000.][0],
                               10 * np.log10(231.), delta=0.05)

    def test_a_weighting(self):
        np.testing.assert_allclose(
            analyzer.a_weighting([100., 1000., 10000.]),
            [-19.1, 0., -2.5], atol=0.06)
        low = fed(frequency=100.)
        weighted = fed(frequency=100., weighting='A')
        self.assertAlmostEqual(weighted.level - low.level, -19.1, delta=0.2)

    def test_averaging_peak_hold_and_reset(self):
        window = fed(blocks=10)
        for _ in range(20):
            window.update(np.zeros(SIZE), redraw=False)
        # Twenty blocks of silence with the fast time constant: the
        # running level is far down, the peak hold and the peak are
        # where the tone left them, and the equivalent level is a third
        # of the energy, 4.77 dB down.
        self.assertLess(window.level, -80.)
        self.assertAlmostEqual(np.max(window.peakHold),
                               np.max(fed(blocks=10).spectrum), delta=0.01)
        self.assertAlmostEqual(window.peakLevel, -6.02, delta=0.05)
        self.assertAlmostEqual(window.equivalentLevel, -6.02 - 4.77,
                               delta=0.05)
        # The slow time constant falls 10 lg(e) / 8 = 0.54 dB in each
        # block of an eighth of a second.
        slow = fed(blocks=40, timeConstant=1.)
        before = slow.level
        slow.update(np.zeros(SIZE), redraw=False)
        self.assertAlmostEqual(before - slow.level, 10 * np.log10(np.e) / 8.,
                               delta=0.1)
        window.reset()
        self.assertEqual(window.peakLevel, -np.inf)

    def test_controls_change_what_is_shown(self):
        window = fed()
        window.set('view', 'third octaves')
        self.assertEqual(len(window.spectrumAxes.patches),
                         window.centres.size)
        window.set('timeConstant', 'slow')
        self.assertEqual(window.timeConstant, 1.)
        with self.assertRaises(ValueError):
            window.set('blockSize', 1024)

    def test_runs_on_a_simulated_input_without_a_sound_card(self):
        def broken(*arguments, **options):
            raise OSError('no input device')
        fake = types.SimpleNamespace(InputStream=broken)
        window = analyzer.Analyzer(FS, SIZE, show=False)
        with mock.patch.dict(sys.modules, {'sounddevice': fake}):
            window.start()
        self.assertTrue(window.simulated)
        self.assertIn('simulated', window.figure._suptitle.get_text())
        for _ in range(5):
            window._tick()
        # The tone of the simulation is 20 dB below full scale.
        self.assertAlmostEqual(window.level, -20., delta=0.5)
        window.stop()
        window.close()


if __name__ == '__main__':
    unittest.main()
