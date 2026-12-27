"""
Tests for pytta.interop, the conversion between PyTTa and pyfar signals.
"""
import unittest

import numpy as np

import pytta
from pytta import interop

try:
    import pyfar
except ImportError:  # pragma: no cover
    pyfar = None


@unittest.skipIf(pyfar is None, 'pyfar is not installed')
class TestPyfar(unittest.TestCase):

    def test_to_pyfar_keeps_samples_layout_and_normalization(self):
        # PyTTa holds (samples, channels), pyfar (channels, samples). A
        # power signal takes the rms normalization, an energy one takes none.
        rng = np.random.default_rng(1)
        time = rng.standard_normal((64, 2)).astype('float32')
        power = pytta.SignalObj(time, 'time', samplingRate=48000,
                                signalType='power', comment='noise')
        energy = pytta.SignalObj(time, 'time', samplingRate=48000,
                                 signalType='energy')
        out = interop.to_pyfar(power)
        self.assertEqual(out.cshape, (2,))
        self.assertEqual(out.sampling_rate, 48000)
        self.assertEqual(out.comment, 'noise')
        np.testing.assert_array_equal(out.time, time.T)
        self.assertEqual(out.fft_norm, 'rms')
        self.assertEqual(interop.to_pyfar(energy).fft_norm, 'none')

    def test_from_pyfar_flattens_the_channel_shape_in_c_order(self):
        # cshape (2, 3) becomes 6 channels, channel 4 being [1, 1].
        time = np.zeros((2, 3, 32))
        time[1, 1, 5] = 1.0
        out = interop.from_pyfar(pyfar.Signal(time, 44100, comment='ir'))
        self.assertEqual(out.timeSignal.shape, (32, 6))
        self.assertEqual(out.samplingRate, 44100)
        self.assertEqual(out.signalType, 'energy')
        self.assertEqual(out.comment, 'ir')
        expected = np.zeros((32, 6), dtype='float32')
        expected[5, 4] = 1.0
        np.testing.assert_array_equal(out.timeSignal, expected)
        rms = pyfar.Signal(time, 44100, fft_norm='rms')
        self.assertEqual(interop.from_pyfar(rms).signalType, 'power')

    def test_round_trip_of_an_impulse_response(self):
        # An ImpulsiveResponse goes out as its impulse response, and comes
        # back sample by sample.
        time = np.zeros((128, 1), dtype='float32')
        time[3, 0] = 0.5
        ir = pytta.ImpulsiveResponse(ir=pytta.SignalObj(
            time, 'time', samplingRate=8000, signalType='energy'))
        back = interop.from_pyfar(interop.to_pyfar(ir))
        np.testing.assert_array_equal(back.timeSignal, time)
        self.assertEqual(back.signalType, 'energy')

    def test_what_cannot_be_converted_raises(self):
        # More channels than samples would be transposed by SignalObj, and
        # a SignalObj holds real signals only.
        with self.assertRaises(ValueError):
            interop.from_pyfar(pyfar.Signal(np.zeros((8, 4)), 44100))
        with self.assertRaises(ValueError):
            interop.from_pyfar(pyfar.Signal(np.zeros((1, 16), dtype=complex),
                                            44100, is_complex=True))
        with self.assertRaises(TypeError):
            interop.from_pyfar(pyfar.TimeData(np.zeros(16), np.arange(16.)))
        with self.assertRaises(TypeError):
            interop.to_pyfar(np.zeros(16))


if __name__ == '__main__':
    unittest.main()
