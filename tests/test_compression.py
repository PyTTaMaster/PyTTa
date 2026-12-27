"""
Tests for pytta.compression with a system of known compression: the
fundamental of a sine of amplitude A through y = x - a x^3 has the
amplitude A (1 - 3/4 a A^2). Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import compression

A_COEF = 0.1


def cubic(inputLevels):
    amplitude = 10 ** (np.asarray(inputLevels) / 20)
    return 20 * np.log10(amplitude * (1 - 0.75 * A_COEF * amplitude ** 2))


class TestCompression(unittest.TestCase):

    def test_compression_is_the_fall_of_the_gain(self):
        # At an amplitude of 1 the gain is 1 - 0.075: 0.68 dB of
        # compression. A linear system has none.
        levels = np.array([-40., -20., 0.])
        np.testing.assert_allclose(
            compression.gain_compression(levels, cubic(levels)),
            [0., 0.0065, 0.6772], atol=1e-3)
        np.testing.assert_allclose(
            compression.gain_compression(levels, levels + 12.), 0.,
            atol=1e-12)
        np.testing.assert_allclose(
            compression.level_linearity(levels, cubic(levels))[-1], -0.6772,
            atol=1e-3)

    def test_compression_point_of_1_dB(self):
        # 1 - 0.075 A^2 = 10^(-1/20) at A = 1.2041, that is 1.613 dB.
        levels = np.arange(-40., 4.5, 0.5)
        point = compression.compression_point(levels, cubic(levels))
        self.assertAlmostEqual(point, 1.613, delta=0.01)
        self.assertTrue(np.isnan(compression.compression_point(
            levels, cubic(levels), drop=6.)))

    def test_one_point_for_each_frequency(self):
        # Two columns: one that compresses and one that does not.
        levels = np.arange(-40., 4.5, 0.5)
        both = np.stack([cubic(levels), levels + 3.], axis=1)
        point = compression.compression_point(levels, both)
        self.assertAlmostEqual(point[0], 1.613, delta=0.01)
        self.assertTrue(np.isnan(point[1]))

    def test_thermal_compression_is_the_fall_from_the_start(self):
        fall = compression.thermal_compression([[90., 88.], [89.2, 88.],
                                                [88.5, 87.9]])
        np.testing.assert_allclose(fall, [[0., 0.], [0.8, 0.], [1.5, 0.1]])


if __name__ == '__main__':
    unittest.main()
