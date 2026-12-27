"""
Tests for pytta.edu.comparison, the ABX and MUSHRA tests. Each test pins
one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import comparison

FS = 44100
TONE = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(FS // 4) / FS)


class TestABX(unittest.TestCase):

    def test_probability_of_a_score_by_guessing(self):
        # 12 or more of 16: 0.0384. 8 or more of 16: 0.598. All 10: 1/1024.
        self.assertAlmostEqual(comparison.abx_p_value(12, 16), 0.0384,
                               places=4)
        self.assertAlmostEqual(comparison.abx_p_value(8, 16), 0.5982,
                               places=4)
        self.assertAlmostEqual(comparison.abx_p_value(10, 10), 1 / 1024)

    def test_session_counts_the_correct_answers(self):
        # A listener who always knows X, and one who always says A.
        session = comparison.ABXSession(16, seed=1)
        while not session.finished:
            session.answer(session.x)
        self.assertEqual(session.result()['numCorrect'], 16)
        session = comparison.ABXSession(16, seed=1)
        asA = sum(x == 'A' for x in session._xs)
        while not session.finished:
            session.answer('A')
        self.assertEqual(session.result()['numCorrect'], asA)
        with self.assertRaises(RuntimeError):
            session.answer('A')

    def test_window_shows_the_score_only_at_the_end(self):
        test = comparison.ABXTest(TONE, 0.5 * TONE, FS, numTrials=4, seed=2,
                                  show=False)
        for _ in range(4):
            self.assertNotIn('correct', test._text.get_text())
            test.respond(test.session.x)
        self.assertIn('4 of 4 correct', test._text.get_text())
        self.assertAlmostEqual(test.result()['pValue'], 1 / 16)
        self.assertIsNone(test.respond('A'))
        test.close()


class TestMUSHRA(unittest.TestCase):

    def test_anchor_keeps_the_low_and_loses_the_high_frequencies(self):
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(FS)
        anchor = comparison.lowpass_anchor(noise, FS)
        spectrum = np.abs(np.fft.rfft(anchor)) / np.abs(np.fft.rfft(noise))
        self.assertAlmostEqual(np.median(spectrum[500:2000]), 1., places=3)
        # An octave above the cut-off it is more than 40 dB down.
        self.assertLess(np.median(spectrum[7000:8000]), 1e-2)

    def test_ratings_go_back_to_their_versions(self):
        # Whatever the hidden order, a listener who rates by the name of
        # the version gets the scores in the order of the conditions.
        session = comparison.MushraSession(['codec'], numTrials=3, seed=5)
        self.assertEqual(session.conditions, ['reference', 'anchor',
                                              'codec'])
        worth = {'reference': 100., 'anchor': 20., 'codec': 70.}
        for trial, order in enumerate(session.order):
            self.assertFalse(session.complete(trial))
            for position, name in enumerate(order):
                session.rate(trial, position, worth[name])
            self.assertTrue(session.complete(trial))
        np.testing.assert_array_equal(session.scores(),
                                      [[100., 20., 70.]] * 3)

    def test_mean_and_confidence_interval(self):
        # Ratings 60, 70 and 80: mean 70, s = 10, and t(0.975, 2) = 4.303,
        # so the half-width is 4.303 x 10 / 3^(1/2) = 24.84.
        mean, halfWidth = comparison.mushra_statistics([[60.], [70.], [80.]])
        self.assertAlmostEqual(mean[0], 70.)
        self.assertAlmostEqual(halfWidth[0], 24.84, places=2)

    def test_listeners_who_miss_the_reference_are_set_aside(self):
        # Ten trials: one listener finds the reference every time, one
        # misses it once (10 %), and one misses it twice (20 %).
        scores = np.full((3, 10, 2), 100.)
        scores[1, 0, 0] = 80.
        scores[2, :2, 0] = 80.
        np.testing.assert_array_equal(comparison.mushra_screen(scores),
                                      [False, False, True])

    def test_window_runs_a_test(self):
        test = comparison.MushraTest(TONE, {'codec': 0.9 * TONE}, FS,
                                     seed=3, show=False)
        self.assertFalse(test.next())
        worth = {'reference': 100., 'anchor': 15., 'codec': 80.}
        for position, name in enumerate(test.session.order[0]):
            test.rate(position, worth[name])
            self.assertEqual(test._sliders[position].val, worth[name])
        self.assertTrue(test.next())
        self.assertTrue(test.finished)
        result = test.result()
        np.testing.assert_array_equal(result['mean'], [100., 15., 80.])
        test.close()


if __name__ == '__main__':
    unittest.main()
