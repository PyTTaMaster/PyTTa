"""
Tests for pytta.validation, the comparison of the room acoustic parameters
with decays of known parameters. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import validation


class TestValidation(unittest.TestCase):

    def test_parameters_of_an_exponential_decay(self):
        # T = 1 s: C80 = 10 lg(exp(0.08 x 13.82) - 1) = 3.05 dB,
        # D50 = 1 - exp(-0.05 x 13.82) = 0.499 and Ts = 1 / 13.82 = 72.4 ms.
        # C80 and D50 are two views of the same early energy.
        expected = validation.expected_parameters(1.)
        self.assertAlmostEqual(expected['C80'], 3.0534, places=4)
        self.assertAlmostEqual(expected['D50'], 0.4988, places=4)
        self.assertAlmostEqual(expected['Ts'], 0.07238, places=5)
        self.assertEqual(expected['T30'], 1.)
        early80 = 1 - np.exp(-0.08 * 6 * np.log(10))
        self.assertAlmostEqual(expected['C80'],
                               10 * np.log10(early80 / (1 - early80)))

    def test_reference_decay_has_the_decay_asked(self):
        # Without any band filter, the backward integration of the
        # squared response falls 60 dB in T.
        ir = validation.reference_decay(0.8, seed=3)
        energy = np.array(ir.timeSignal[:, 0], dtype=float) ** 2
        curve = np.cumsum(energy[::-1])[::-1]
        level = 10 * np.log10(curve / curve[0])
        time = np.arange(level.size) / ir.samplingRate
        inside = (level <= -5) & (level >= -35)
        slope = np.polyfit(time[inside], level[inside], 1)[0]
        self.assertAlmostEqual(-60 / slope, 0.8, delta=0.02)
        self.assertEqual(ir.signalType, 'energy')

    def test_room_analysis_in_the_bands_from_1_kHz(self):
        # From 1 kHz to 4 kHz every parameter of pytta.RoomAnalysis is
        # within one just noticeable difference of the expected value.
        result = validation.room_analysis(1., numRealizations=3,
                                          minFreq=1000., maxFreq=4000.)
        np.testing.assert_allclose(result['bands'], [1000., 2000., 4000.],
                                   rtol=0.02)
        for name in validation.JND:
            self.assertTrue(np.all(result[name]['within']), name)
        text = validation.summary(result)
        print('\n' + text)
        self.assertIn('C80  expected 3.053 dB', text)
        self.assertIn('in JND', text)

    def test_deviation_is_counted_in_just_noticeable_differences(self):
        # 5 % of the expected value for the times, 1 dB for C80, 0.05 for
        # D50 and 10 ms for Ts.
        result = validation.room_analysis(1., numRealizations=1,
                                          minFreq=1000., maxFreq=1000.)
        for name, unit in (('T30', 0.05), ('C80', 1.), ('D50', 0.05),
                           ('Ts', 0.010)):
            entry = result[name]
            np.testing.assert_allclose(entry['jnd'],
                                       entry['deviation'] / unit)


if __name__ == '__main__':
    unittest.main()
