"""
Tests for pytta.uncertainty with the rules of the GUM (JCGM 100:2008) and
of its Supplement 1 (JCGM 101:2008). Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import uncertainty


class TestUncertainty(unittest.TestCase):

    def test_type_a_is_the_standard_deviation_of_the_mean(self):
        # Deviations 0, 0.2, -0.2 and 0 from the mean 10.1: s^2 = 0.08 / 3,
        # and u = s / 2 = 0.0816, with 3 degrees of freedom.
        mean, u, dof = uncertainty.type_a([10.1, 10.3, 9.9, 10.1])
        self.assertAlmostEqual(mean, 10.1)
        self.assertAlmostEqual(u, np.sqrt(0.08 / 3) / 2)
        self.assertEqual(dof, 3)

    def test_type_b_divides_the_half_width_by_the_distribution(self):
        # Half-width 0.5: 0.2887 rectangular, 0.2041 triangular, 0.3536
        # arcsine. An expanded uncertainty of 0.5 with k = 2 is 0.25.
        for name, u in (('rectangular', 0.2887), ('triangular', 0.2041),
                        ('arcsine', 0.3536), ('normal', 0.25)):
            self.assertAlmostEqual(uncertainty.type_b(0.5, name), u,
                                   places=4)

    def test_law_of_propagation_for_a_product_and_for_correlation(self):
        # y = x1 x2 with 1 % in each input has 2^(1/2) % in the output:
        # 6 * 0.014142 = 0.08485. For a sum, a correlation of +1 adds the
        # uncertainties, 0.05, and -1 subtracts them, 0.01.
        product = uncertainty.combine(lambda a, b: a * b, [2., 3.],
                                      [0.02, 0.03])
        self.assertAlmostEqual(product['y'], 6.)
        self.assertAlmostEqual(product['u'], 0.084853, places=6)
        np.testing.assert_allclose(product['sensitivity'], [3., 2.])
        for r, expected in ((1., 0.05), (-1., 0.01)):
            total = uncertainty.combine(lambda a, b: a + b, [2., 3.],
                                        [0.02, 0.03], [[1., r], [r, 1.]])
            self.assertAlmostEqual(total['u'], expected, places=9)

    def test_standardized_level_difference(self):
        # DnT = L1 - L2 + 10 lg(T / 0.5). The reverberation time enters
        # with c = 10 / (T ln 10) = 4.343 dB/s: 0.05 s brings 0.217 dB,
        # and u = (0.5^2 + 0.8^2 + 0.217^2)^(1/2) = 0.968 dB.
        result = uncertainty.combine(
            lambda L1, L2, T: L1 - L2 + 10 * np.log10(T / 0.5),
            [80., 30., 1.], [0.5, 0.8, 0.05])
        self.assertAlmostEqual(result['y'], 53.0103, places=4)
        self.assertAlmostEqual(result['contributions'][2], 0.2171, places=4)
        self.assertAlmostEqual(result['u'], 0.9681, places=4)

    def test_effective_degrees_of_freedom_and_coverage_factor(self):
        # Two equal contributions with 10 degrees of freedom each give
        # 4 / (1/10 + 1/10) = 20, and Table G.2 gives k = 2.13 for 20 and
        # 2.87 for 4 at 95.45 %. A Type B input with infinite degrees of
        # freedom leaves the other one alone: 4 / (1 / 10) = 40.
        self.assertAlmostEqual(uncertainty.effective_dof([1., 1.],
                                                         [10, 10]), 20.)
        self.assertAlmostEqual(uncertainty.effective_dof([1., 1.],
                                                         [10, np.inf]), 40.)
        self.assertAlmostEqual(uncertainty.coverage_factor(20), 2.13,
                               places=2)
        self.assertAlmostEqual(uncertainty.coverage_factor(4), 2.87,
                               places=2)
        self.assertAlmostEqual(uncertainty.coverage_factor(), 2.0, places=2)
        self.assertAlmostEqual(uncertainty.coverage_factor(np.inf, 0.95),
                               1.96, places=2)

    def test_monte_carlo_matches_the_law_where_the_model_is_linear(self):
        # A sum of a normal and a rectangular input: u = (0.3^2 + 0.4^2)
        # ^(1/2) = 0.5 by both methods.
        result = uncertainty.monte_carlo(lambda a, b: a + b, [1., 2.],
                                         [0.3, 0.4],
                                         ['normal', 'rectangular'], seed=1)
        self.assertAlmostEqual(result['y'], 3., delta=0.01)
        self.assertAlmostEqual(result['u'], 0.5, delta=0.005)

    def test_monte_carlo_shows_what_the_law_misses_in_a_level(self):
        # The level 10 lg(x) of a mean square known to 40 %: the law of
        # propagation gives a symmetric 1.74 dB around 0 dB. The
        # distribution of the level is skewed to the low side, with a
        # mean below 0 dB and a longer lower half of the interval.
        def level(x):
            return 10 * np.log10(x)
        law = uncertainty.combine(level, [1.], [0.4])
        self.assertAlmostEqual(law['u'], 4.3429 * 0.4, places=3)
        result = uncertainty.monte_carlo(level, [1.], [0.4],
                                         ['rectangular'], seed=1)
        low, high = result['interval']
        print(f"\n  law: 0 +- {law['u']:.2f} dB; Monte Carlo: mean "
              f"{result['y']:.2f} dB, u {result['u']:.2f} dB, 95 % from "
              f"{low:.2f} to {high:.2f} dB")
        self.assertLess(result['y'], -0.3)
        self.assertGreater(-low, 1.5 * high)


if __name__ == '__main__':
    unittest.main()
