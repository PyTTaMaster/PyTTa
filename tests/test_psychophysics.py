"""
Tests for pytta.psychophysics: each adaptive procedure converges on the
point it claims. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import psychophysics as pp

THRESHOLD, SLOPE = -5., 0.15


def results(make, numItems=1, count=300):
    found = [pp.run(make(), pp.listener(THRESHOLD, SLOPE, numItems=numItems,
                                        seed=seed)) for seed in range(count)]
    return np.array([value for value in found if value is not None])


class TestPsychophysics(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_psychometric_function_and_its_inverse(self):
        self.assertAlmostEqual(float(pp.psychometric(-5., -5., 0.15)), 0.5)
        # Two alternatives: from 0.5 to 1, 0.75 in the middle.
        self.assertAlmostEqual(
            float(pp.psychometric(-5., -5., 0.15, guess=0.5)), 0.75)
        for proportion in (0.5, 0.707, 0.794):
            level = pp.level_at(proportion, -5., 0.15)
            self.assertAlmostEqual(float(pp.psychometric(level, -5., 0.15)),
                                   proportion)

    def test_steps_of_the_two_down_one_up_staircase(self):
        # Right, right: down. Right, wrong: up. Wrong: up. 4 dB steps
        # until the second reversal, then 2 dB.
        staircase = pp.UpDown(2, start=10., numTrials=9)
        for response in (1, 1, 1, 0, 0, 1, 1, 1, 1):
            staircase.answer(response)
        self.assertEqual(staircase.track,
                         [10., 10., 6., 6., 10., 14., 14., 12., 12.])
        self.assertEqual(staircase.reversals, [6., 14.])
        self.assertAlmostEqual(staircase.target, 0.7071, places=4)
        with self.assertRaises(RuntimeError):
            staircase.answer(1)

    def test_staircases_converge_where_p_to_the_n_is_one_half(self):
        for numDown, proportion in ((1, 0.5), (2, 0.7071), (3, 0.7937)):
            found = results(lambda: pp.UpDown(numDown, 10., numTrials=80))
            self.assertAlmostEqual(
                np.mean(found), pp.level_at(proportion, THRESHOLD, SLOPE),
                delta=0.6)

    def test_weighted_staircase_converges_on_its_target(self):
        staircase = pp.WeightedUpDown(0.75, stepDown=1.)
        self.assertAlmostEqual(staircase.stepUp, 3.)
        found = results(lambda: pp.WeightedUpDown(0.75, 10., 1.,
                                                  numTrials=80))
        self.assertAlmostEqual(np.mean(found),
                               pp.level_at(0.75, THRESHOLD, SLOPE),
                               delta=0.6)

    def test_stochastic_approximation_shrinks_its_steps(self):
        # Robbins and Monro: wrong, wrong, right from 0 with c = 10 and
        # a target of 0.5 moves by +5, +2.5 and -1.67.
        plain = pp.StochasticApproximation(0.5, 0., 10., accelerated=False,
                                           numTrials=3)
        for response in (0, 0, 1):
            plain.answer(response)
        np.testing.assert_allclose(plain.track + [plain.level],
                                   [0., 5., 7.5, 7.5 - 10 / 6], atol=1e-9)
        # Kesten keeps the step while the direction does not change.
        fast = pp.StochasticApproximation(0.5, 0., 10., numTrials=4)
        for response in (0, 0, 0, 0):
            fast.answer(response)
        np.testing.assert_allclose(fast.track + [fast.level],
                                   [0., 5., 7.5, 10., 12.5])
        found = results(lambda: pp.StochasticApproximation(0.5, 10.))
        self.assertAlmostEqual(np.mean(found), THRESHOLD, delta=0.5)

    def test_bayesian_procedure_narrows_and_spreads_less(self):
        procedure = pp.Bayesian(np.arange(-30., 30.5, 0.5), slope=SLOPE,
                                numTrials=30)
        before = procedure.deviation()
        pp.run(procedure, pp.listener(THRESHOLD, SLOPE, seed=0))
        self.assertLess(procedure.deviation(), 0.2 * before)
        self.assertAlmostEqual(np.sum(procedure.posterior()), 1.)
        bayes = results(lambda: pp.Bayesian(np.arange(-30., 30.5, 0.5),
                                            slope=SLOPE, numTrials=30))
        stairs = results(lambda: pp.UpDown(1, 10., numTrials=30))
        self.assertAlmostEqual(np.mean(bayes), THRESHOLD, delta=0.5)
        # With 30 trials its results spread less than those of the
        # 1 down, 1 up staircase, by some 15 %.
        self.assertLess(np.std(bayes), 0.95 * np.std(stairs))

    def test_brand_and_kollmeier_step_follows_the_score(self):
        # All five words right at 0 dB with a target of 0.5 and a slope
        # of 0.15: -1.5 x 0.5 / 0.15 = -5 dB. Then three of five right:
        # -1.5 x 0.1 / 0.15 = -1 dB.
        procedure = pp.BrandKollmeier(numTrials=20)
        procedure.answer(1.)
        self.assertAlmostEqual(procedure.level, -5.)
        procedure.answer(0.6)
        self.assertAlmostEqual(procedure.level, -6.)
        found = results(lambda: pp.BrandKollmeier(start=10.), numItems=5)
        self.assertAlmostEqual(np.mean(found), THRESHOLD, delta=0.4)
        self.assertLess(np.std(found), 1.2)

    def test_panel_shows_the_point_of_each_procedure(self):
        panel = pp.ProcedurePanel(show=False)
        self.assertAlmostEqual(panel.goal, -5.)
        self.assertLess(abs(panel.bias), 0.7)
        panel.set(procedure='2 down, 1 up')
        self.assertAlmostEqual(panel.goal,
                               float(pp.level_at(0.7071, -5., 0.15)),
                               places=3)
        for name in ('3 down, 1 up', 'weighted, 75 %',
                     'stochastic approximation', 'Bayesian',
                     'Brand and Kollmeier'):
            panel.set(procedure=name)
            self.assertLess(abs(panel.bias), 1., name)


if __name__ == '__main__':
    unittest.main()
