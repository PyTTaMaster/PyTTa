"""
Tests for pytta.exchange, the text files of other measurement programs.
Each test pins one rule.
"""
import os
import tempfile
import unittest

import numpy as np

from pytta import exchange

REW_FRD = '''* Measurement data measured by REW V5.20
* Source: Speaker
* Format: 96000 Hz
* Freq(Hz) SPL(dB) Phase(degrees)
20.000 71.342 127.4530
40.000 77.365 60.1200
80.000 80.010 -15.0000
'''

REW_IR = '''Impulse Response data saved by REW V5.19
IR is normalised
IR window has not been applied
0.25 // Peak value before normalisation
2 // Peak index
5 // Response length
2.0833333333333333E-5 // Sample interval (seconds)
-4.1666666666666665E-5 // Start time (seconds)
* Data start
0.0
-0.5
1.0
0.25
0.0
'''


class TestExchange(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.folder.cleanup()

    def path(self, name, text=None):
        path = os.path.join(self.folder.name, name)
        if text is not None:
            with open(path, 'w') as file:
                file.write(text)
        return path

    def test_frd_with_a_header_of_comments(self):
        data = exchange.read_frd(self.path('rew.frd', REW_FRD))
        np.testing.assert_array_equal(data['frequency'], [20., 40., 80.])
        np.testing.assert_array_equal(data['magnitude'],
                                      [71.342, 77.365, 80.010])
        self.assertAlmostEqual(abs(data['response'][2]), 10 ** (80.01 / 20))
        self.assertAlmostEqual(np.angle(data['response'][2], deg=True), -15.)
        self.assertEqual(len(data['comments']), 4)

    def test_separators_titles_and_a_missing_phase(self):
        # Commas, semicolons and tabs, a line of column titles with no
        # comment mark, and no phase column.
        text = 'Hz;dB\n100,-3.5\n200;\t-4.5\n'
        data = exchange.read_frd(self.path('plain.frd', text))
        np.testing.assert_array_equal(data['magnitude'], [-3.5, -4.5])
        np.testing.assert_array_equal(data['phase'], [0., 0.])
        with self.assertRaises(ValueError):
            exchange.read_frd(self.path('empty.frd', '* nothing\n'))

    def test_frd_and_zma_come_back_as_they_were_written(self):
        freq = np.array([10., 100., 1000.])
        response = np.array([0.5 + 0.5j, -2.0 + 0j, 0.01j])
        exchange.write_frd(self.path('out.frd'), freq, response,
                           'written by a test\nsecond line')
        back = exchange.read_frd(self.path('out.frd'))
        np.testing.assert_allclose(back['response'], response, rtol=1e-5)
        self.assertEqual(back['comments'][1], '* second line')
        impedance = np.array([6.5 + 1j, 30. - 12j, 8. + 4j])
        exchange.write_zma(self.path('out.zma'), freq, impedance)
        back = exchange.read_zma(self.path('out.zma'))
        np.testing.assert_allclose(back['impedance'], impedance, rtol=1e-5)
        np.testing.assert_allclose(back['magnitude'], np.abs(impedance),
                                   rtol=1e-6)

    def test_rew_impulse_response(self):
        # A sample interval of 1 / 48000 s, a start two samples before
        # zero, and samples scaled back by the peak of 0.25.
        ir, info = exchange.read_rew_ir(self.path('ir.txt', REW_IR))
        self.assertEqual(ir.samplingRate, 48000)
        self.assertEqual(ir.signalType, 'energy')
        np.testing.assert_allclose(ir.timeSignal[:, 0],
                                   [0., -0.125, 0.25, 0.0625, 0.])
        self.assertAlmostEqual(info['startTime'], -2 / 48000)
        self.assertEqual(info['peak'], 0.25)
        with self.assertRaises(ValueError):
            exchange.read_rew_ir(self.path('rew.frd', REW_FRD))


if __name__ == '__main__':
    unittest.main()
