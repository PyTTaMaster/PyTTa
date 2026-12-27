"""
Tests for pytta.intermodulation with the definitions of IEC 60268-3:2018.
The system is y = x + a2 x^2 + a3 x^3, whose intermodulation products
follow from the product of two sines. Each test pins one rule.

With x = A1 sin(w1 t) + A2 sin(w2 t):
    a2 x^2 gives a2 A1 A2 at f2 - f1 and at f2 + f1;
    a3 x^3 gives 3/4 a3 A1^2 A2 at f2 - 2 f1 and at f2 + 2 f1,
    3/4 a3 A1 A2^2 at 2 f2 - f1, 3/4 a3 A1^2 A2 at 2 f1 - f2,
    and changes the tone f2 to A2 (1 + a3 (3/4 A2^2 + 3/2 A1^2)).
"""
import unittest

import numpy as np

from pytta import intermodulation as imd

FS = 96000


class TestIntermodulation(unittest.TestCase):

    def test_two_tones_have_the_ratio_and_the_peak_asked(self):
        tones = imd.two_tone('smpte', samplingRate=FS)
        self.assertAlmostEqual(imd.component(tones, 60.), 0.8, places=5)
        self.assertAlmostEqual(imd.component(tones, 7000.), 0.2, places=5)
        self.assertEqual(tones.numSamples, 2 * FS)

    def test_modulation_distortion_of_second_order(self):
        # A1 = 0.8 and A2 = 0.2 with a2 = 0.01: the two sidebands of
        # a2 A1 A2 over A2 are 2 a2 A1 = 1.6 %, and a fifth of that over
        # the reference output. No third order.
        x = np.array(imd.two_tone(60., 7000., 4., samplingRate=FS)
                     .timeSignal[:, 0], dtype=float)
        result = imd.modulation_distortion(x + 0.01 * x**2, 60., 7000., FS)
        self.assertAlmostEqual(result['d2'], 1.6, places=3)
        self.assertAlmostEqual(result['d2_ref'], 0.32, places=3)
        self.assertLess(result['d3'], 1e-3)

    def test_modulation_distortion_of_third_order(self):
        # a3 = 0.01: 2 x 3/4 a3 A1^2 over 1 + a3 (3/4 A2^2 + 3/2 A1^2),
        # that is 0.96 / 1.0099 = 0.9506 %. No second order.
        x = np.array(imd.two_tone(60., 7000., 4., samplingRate=FS)
                     .timeSignal[:, 0], dtype=float)
        result = imd.modulation_distortion(x + 0.01 * x**3, 60., 7000., FS)
        self.assertAlmostEqual(result['d3'], 0.9506, places=3)
        self.assertLess(result['d2'], 1e-3)

    def test_difference_frequency_distortion(self):
        # Two tones of 0.5 at 19 kHz and 20 kHz. With a2 = 0.01 the
        # component at 1 kHz is a2 A1 A2 = 0.0025, over 2 A2 = 1: 0.25 %.
        # With a3 = 0.01 the components at 18 kHz and 21 kHz add to
        # 0.001875 over 2 x 0.5028: 0.1864 %.
        x = np.array(imd.two_tone('ccif', samplingRate=FS)
                     .timeSignal[:, 0], dtype=float)
        second = imd.difference_frequency_distortion(x + 0.01 * x**2,
                                                     19000., 20000., FS)
        third = imd.difference_frequency_distortion(x + 0.01 * x**3,
                                                    19000., 20000., FS)
        self.assertAlmostEqual(second['d2'], 0.25, places=3)
        self.assertAlmostEqual(third['d3'], 0.1864, places=3)

    def test_components_too_close_to_tell_apart_raise(self):
        # 0.1 s resolves 40 Hz, and the sidebands of 60 Hz are 60 Hz from
        # the tone but the tone f1 is 60 Hz from zero: 0.05 s is too short.
        x = np.zeros(int(0.05 * FS))
        with self.assertRaises(ValueError):
            imd.modulation_distortion(x, 60., 7000., FS)


if __name__ == '__main__':
    unittest.main()
