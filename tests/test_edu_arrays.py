"""
Tests for pytta.edu.arrays, the directivity of line arrays, the piston and
first-order microphones. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import arrays


class TestArrays(unittest.TestCase):

    def test_line_array_nulls_and_grating_lobes(self):
        # 8 sources 0.1 m apart at 857.5 Hz, where the wavelength is
        # 0.4 m: unity to the front and the first null where
        # sin(theta) = lambda / (N d) = 0.5, at 30 degrees.
        self.assertAlmostEqual(arrays.line_array(0., 8, 0.1, 857.5), 1.)
        self.assertAlmostEqual(
            arrays.line_array(np.radians(30.), 8, 0.1, 857.5), 0.,
            delta=1e-9)
        # With the spacing of one wavelength a second beam points along
        # the line.
        self.assertAlmostEqual(
            abs(arrays.line_array(np.pi / 2, 8, 0.4, 857.5)), 1.)

    def test_steering_turns_the_beam(self):
        steer = np.radians(20.)
        theta = np.radians(np.linspace(-90, 90, 3601))
        pattern = np.abs(arrays.line_array(theta, 8, 0.1, 857.5, steer))
        self.assertAlmostEqual(np.degrees(theta[np.argmax(pattern)]), 20.,
                               delta=0.05)
        self.assertAlmostEqual(arrays.line_array(steer, 8, 0.1, 857.5,
                                                 steer), 1.)

    def test_piston_has_its_first_null_at_383(self):
        # k a sin(theta) = 3.8317: with k a = 2 x 3.8317 that is 30
        # degrees. At low frequencies it radiates in every direction.
        radius = 0.1
        frequency = 2 * 3.8317 * 343. / (2 * np.pi * radius)
        self.assertAlmostEqual(
            arrays.piston(np.radians(30.), radius, frequency), 0.,
            delta=1e-4)
        self.assertAlmostEqual(arrays.piston(np.pi / 2, radius, 50.), 1.,
                               delta=0.002)
        self.assertEqual(arrays.piston(0., radius, 5000.), 1.)

    def test_directivity_index_of_the_first_order_patterns(self):
        # 0 dB for the omnidirectional, 10 lg(3) = 4.77 dB for the
        # cardioid and for the figure of eight, and 6.02 dB for the
        # hypercardioid, which is the highest of the family.
        for A, expected in ((1., 0.), (0.5, 4.771), (0., 4.771),
                            (0.25, 6.021)):
            index = arrays.directivity_index(
                lambda theta: arrays.first_order(theta, A))
            self.assertAlmostEqual(index, expected, places=2)
        # The cardioid hears nothing from behind.
        self.assertAlmostEqual(arrays.first_order(np.pi, 0.5), 0.)

    def test_demonstrations(self):
        demo = arrays.ArrayDemo(show=False)
        narrow = demo.beamwidth
        demo.set('numSources', 12)
        self.assertLess(demo.beamwidth, 0.6 * narrow)
        demo.set(spacing=0.6, frequency=1000.)
        self.assertIn('grating', demo.axes.get_title())
        demo.close()
        demo = arrays.MicrophoneDemo(show=False)
        self.assertAlmostEqual(demo.index, 4.77, places=2)
        self.assertAlmostEqual(demo.null, 180.)
        demo.set('A', 0.25)
        self.assertAlmostEqual(demo.null, 109.47, places=1)
        demo.set('A', 1.)
        self.assertTrue(np.isnan(demo.null))
        demo.close()


if __name__ == '__main__':
    unittest.main()
