"""
Tests for pytta.edu.listening. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import listening


class TestListening(unittest.TestCase):

    def test_staircase_goes_down_after_two_correct_and_up_after_one_wrong(
            self):
        stairs = listening.Staircase(10., steps=(2., 1.), down=2)
        for answer, level in ((True, 10.), (True, 8.), (True, 8.),
                              (True, 6.), (False, 8.)):
            self.assertEqual(stairs.answer(answer), level)
        # The turn from going down to going up is a reversal, at 6.
        self.assertEqual(stairs.reversals, [6.])

    def test_staircase_closes_on_a_sharp_threshold(self):
        # A listener who is right at 5.3 or above and wrong below it: the
        # run ends within one small step of that level.
        stairs = listening.Staircase(20., steps=(4., 1.), down=2)
        while not stairs.finished:
            stairs.answer(stairs.level >= 5.3)
        self.assertAlmostEqual(stairs.threshold(), 5.3, delta=1.)
        self.assertEqual(len(stairs.reversals), 8)

    def test_two_down_one_up_settles_near_71_percent(self):
        # With a listener of threshold 0 and slope 1, the 70.7 % point is
        # where 0.5 + 0.5 / (1 + exp(-x)) = 0.707: x = -0.35.
        thresholds = []
        for seed in range(40):
            stairs = listening.Staircase(6., steps=(2., 0.5), down=2,
                                         numReversals=14)
            listener = listening.simulated_listener(0., 1., seed=seed)
            while not stairs.finished:
                stairs.answer(listener(stairs.level))
            thresholds.append(stairs.threshold(10))
        self.assertAlmostEqual(np.mean(thresholds), -0.35, delta=0.35)

    def test_psychometric_fit_recovers_threshold_and_slope(self):
        levels = np.arange(-6., 7., 2.)
        trials = np.full(levels.size, 4000)
        correct = np.round(trials * listening.psychometric(levels, 1.5, 0.8))
        threshold, slope = listening.psychometric_fit(levels, correct,
                                                      trials)
        self.assertAlmostEqual(threshold, 1.5, delta=0.02)
        self.assertAlmostEqual(slope, 0.8, delta=0.02)
        self.assertAlmostEqual(listening.psychometric(1.5, 1.5, 0.8), 0.75)

    def test_stimuli_carry_the_difference_asked(self):
        # Level task: the first interval is 6 dB above the second.
        pair = listening.trial('level', 6., targetFirst=True)
        first, second = pair[:13230], pair[-13230:]
        self.assertAlmostEqual(20 * np.log10(np.std(first) / np.std(second)),
                               6., places=6)
        # Frequency task: the second tone is 5 % higher.
        pair = listening.trial('frequency', 5., targetFirst=False, seed=1)

        def frequency(x):
            spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size), 2 ** 18))
            return np.argmax(spectrum) * 44100 / 2 ** 18

        self.assertAlmostEqual(frequency(pair[-13230:])
                               / frequency(pair[:13230]), 1.05, places=3)
        with self.assertRaises(ValueError):
            listening.trial('pitch', 1., True)

    def test_window_runs_an_experiment_to_its_threshold(self):
        test = listening.StaircaseTest('level', seed=3, show=False)
        self.assertEqual(test.stimulus().ndim, 1)
        # The answer is right when it names the interval of the target.
        self.assertTrue(test.respond(1 if test.targetFirst else 2))
        threshold = test.run(lambda level: level >= 1.6)
        self.assertAlmostEqual(threshold, 1.6, delta=0.3)
        self.assertIn('Threshold', test.axes.get_title())
        self.assertIsNone(test.respond(1))
        test.close()

    def test_demonstrations(self):
        demo = listening.MissingFundamentalDemo(show=False, lowest=3)
        np.testing.assert_allclose(demo.harmonics[:2], [600., 800.])
        demo.close()
        demo = listening.PrecedenceDemo(show=False)
        self.assertIn('precedence', demo.region)
        demo.set('delay', 60.)
        self.assertIn('echo', demo.region)
        samples, rate = demo.sound()
        self.assertEqual(samples.shape[1], 2)
        # The right channel starts 60 ms after the left one.
        first = [int(np.flatnonzero(samples[:, k])[0]) for k in (0, 1)]
        self.assertEqual(first[1] - first[0], int(round(0.060 * rate)))
        demo.close()


if __name__ == '__main__':
    unittest.main()
