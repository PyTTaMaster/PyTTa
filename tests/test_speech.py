"""
Tests for pytta.speech: the speech intelligibility index of ANSI S3.5-1997
and the short-time objective intelligibility (STOI and ESTOI). Each test
pins one rule.
"""
import unittest

import numpy as np

from pytta import speech

try:
    import pystoi
except ImportError:  # pragma: no cover
    pystoi = None

NORMAL = speech.standard_speech_spectrum('normal')


def speech_like(fs, snr, seed=1):
    # Noise with a syllable rate of 4 Hz and pauses, and the same with
    # white noise added at the given signal-to-noise ratio in dB.
    rng = np.random.default_rng(seed)
    t = np.arange(3 * fs) / fs
    envelope = (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)) \
        * (np.sin(2 * np.pi * 0.7 * t) > -0.6)
    clean = rng.standard_normal(t.size) * envelope
    noise = 10 ** (-snr / 20) * np.std(clean) * rng.standard_normal(t.size)
    return clean, clean + noise


class TestSII(unittest.TestCase):

    def test_speech_too_loud_loses_by_level_distortion(self):
        # In quiet, speech 30 dB above the normal spectrum is fully
        # audible, and L = 1 - (30 - 10) / 160 leaves SII = 0.875.
        self.assertAlmostEqual(speech.sii(NORMAL + 30), 0.875, places=12)

    def test_noise_at_the_level_of_the_speech(self):
        # E = N gives the audibility (0 + 15) / 30 = 0.5 in the first
        # band. In the others the masking that spreads upwards takes it a
        # little below, so the index is under 0.5. Noise 15 dB above the
        # speech leaves nothing.
        index, steps = speech.sii('normal', NORMAL, details=True)
        self.assertAlmostEqual(steps['audibility'][0], 0.5, places=12)
        self.assertTrue(np.all(steps['audibility'] <= 0.5))
        self.assertTrue(0.44 < index < 0.5)
        self.assertEqual(speech.sii('normal', NORMAL + 15), 0.)

    def test_spread_of_masking_to_the_band_above(self):
        # A noise of 60 dB in the 1 kHz band alone, with no speech to mask
        # itself: C = -80 + 0.6 (60 + 30 - 6.353) = -29.8118, and in the
        # 1250 Hz band Z = 60 + 3.32 C lg(0.89 1250 / 1000) = 55.42 dB.
        noise = np.full(18, -50.)
        noise[8] = 60.
        _, steps = speech.sii(np.full(18, -100.), noise, details=True)
        # It does not spread to the band below.
        self.assertAlmostEqual(steps['masking'][9], 55.417, places=2)
        self.assertLess(steps['masking'][7], -49.)

    def test_hearing_threshold_acts_as_an_internal_noise(self):
        # A threshold that brings the internal noise to the speech level
        # in the 2 kHz band alone gives 0.5 there: X = R + T = E.
        threshold = np.zeros(18)
        threshold[11] = NORMAL[11] + 17.7
        _, steps = speech.sii('normal', threshold=threshold, details=True)
        self.assertAlmostEqual(steps['audibility'][11], 0.5, places=12)

    def test_spectrum_level_of_a_tone(self):
        # 1 Pa rms at 1 kHz: 93.98 dB in a band 231.6 Hz wide, that is
        # 93.98 - 10 lg(231.56) = 70.33 dB per hertz.
        fs = 48000
        t = np.arange(fs) / fs
        level = speech.spectrum_level(np.sqrt(2) * np.sin(2 * np.pi * 1000
                                                          * t), fs)
        self.assertAlmostEqual(level[8], 70.33, places=2)
        self.assertLess(level[9], 0.)


class TestSTOI(unittest.TestCase):

    def test_identical_signals_give_one_and_noise_lowers_it(self):
        clean, _ = speech_like(10000, 0)
        self.assertAlmostEqual(speech.stoi(clean, clean, 10000), 1.0,
                               places=9)
        for extended in (False, True):
            values = [speech.stoi(*speech_like(10000, snr), 10000,
                                  extended=extended) for snr in (20, 5, -5)]
            print('\n  ESTOI' if extended else '\n  STOI ', np.round(values, 4))
            self.assertTrue(values[0] > values[1] > values[2] > 0)

    def test_silence_added_to_both_signals_changes_nothing(self):
        # Frames more than 40 dB below the loudest one are removed.
        clean, noisy = speech_like(10000, 5)
        pause = np.zeros(10000)
        self.assertAlmostEqual(
            speech.stoi(np.r_[clean, pause, clean], np.r_[noisy, pause, noisy],
                        10000),
            speech.stoi(np.r_[clean, clean], np.r_[noisy, noisy], 10000),
            places=3)

    @unittest.skipIf(pystoi is None, 'pystoi is not installed')
    def test_agrees_with_the_reference_implementation(self):
        for fs, tolerance in ((10000, 1e-12), (16000, 1e-4)):
            clean, noisy = speech_like(fs, 5)
            for extended in (False, True):
                self.assertAlmostEqual(
                    speech.stoi(clean, noisy, fs, extended=extended),
                    pystoi.stoi(clean, noisy, fs, extended=extended),
                    delta=tolerance)

    def test_too_short_or_unequal_signals_raise(self):
        with self.assertRaises(ValueError):
            speech.stoi(np.ones(2000), np.ones(2000), 10000)
        with self.assertRaises(ValueError):
            speech.stoi(np.ones(20000), np.ones(20001), 10000)


if __name__ == '__main__':
    unittest.main()
