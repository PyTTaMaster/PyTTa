"""
Tests for the precision in which SignalObj stores its samples. Each test
pins one rule.
"""
import unittest

import numpy as np

import pytta

FS = 8192
TIME = np.arange(FS) / FS
# A full-scale tone and one 200 dB below it, both on exact bins.
LOUD = np.sin(2 * np.pi * 1000. * TIME)
FAINT = 1e-10 * np.sin(2 * np.pi * 2000. * TIME)


def faint_amplitude(signal):
    spectrum = np.fft.rfft(np.asarray(signal.timeSignal[:, 0],
                                      dtype=float))
    return 2 * np.abs(spectrum[2000]) / FS


class TestPrecision(unittest.TestCase):

    def tearDown(self):
        pytta.set_precision('single')

    def test_single_precision_stays_the_default(self):
        self.assertEqual(pytta.get_precision(), 'single')
        signal = pytta.SignalObj(LOUD, 'time', FS)
        self.assertEqual(signal.timeSignal.dtype, np.float32)
        self.assertEqual(signal.timeSignal.nbytes, 4 * FS)

    def test_double_precision_when_asked(self):
        self.assertEqual(pytta.set_precision('double'), 'single')
        self.assertEqual(pytta.get_precision(), 'double')
        signal = pytta.SignalObj(LOUD, 'time', FS)
        self.assertEqual(signal.timeSignal.dtype, np.float64)
        # Twice the memory, and the samples exactly as given.
        self.assertEqual(signal.timeSignal.nbytes, 8 * FS)
        np.testing.assert_array_equal(signal.timeSignal[:, 0], LOUD)
        # A signal assigned later is kept in double too.
        signal.timeSignal = LOUD + FAINT
        self.assertEqual(signal.timeSignal.dtype, np.float64)
        with self.assertRaises(ValueError):
            pytta.set_precision('quad')

    def test_double_keeps_what_single_loses_under_a_loud_component(self):
        # The faint tone is below the rounding of single precision next
        # to the loud one, and well within double.
        single = pytta.SignalObj(LOUD + FAINT, 'time', FS)
        pytta.set_precision('double')
        double = pytta.SignalObj(LOUD + FAINT, 'time', FS)
        self.assertAlmostEqual(faint_amplitude(double) / 1e-10, 1.,
                               delta=1e-3)
        self.assertGreater(abs(faint_amplitude(single) / 1e-10 - 1.), 0.5)


if __name__ == '__main__':
    unittest.main()
