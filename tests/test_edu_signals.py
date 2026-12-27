"""
Tests for pytta.edu.signals and for the base of the demonstrations. Each
test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import signals


class TestSignals(unittest.TestCase):

    def test_alias_folds_around_the_multiples_of_the_sampling_rate(self):
        # At 2000 Hz: 300 Hz stays, 1300 Hz comes back as 700 Hz, 2100 Hz
        # as 100 Hz, and 1000 Hz, half the rate, stays.
        np.testing.assert_allclose(
            signals.alias_frequency([300., 1300., 2100., 1000.], 2000.),
            [300., 700., 100., 1000.])

    def test_quantization_noise_of_a_full_scale_sine(self):
        # 6.02 b + 1.76 dB: 49.93 dB with 8 bits, measured within 0.3 dB.
        time = np.arange(44100) / 44100
        sine = np.sin(2 * np.pi * 441.7 * time)
        error = signals.quantize(sine, 8) - sine
        measured = 10 * np.log10(np.mean(sine ** 2) / np.mean(error ** 2))
        self.assertAlmostEqual(signals.quantization_snr(8), 49.93, places=2)
        self.assertAlmostEqual(measured, 49.93, delta=0.3)

    def test_dither_takes_the_error_away_from_the_signal(self):
        # A sine smaller than half a step is rounded to nothing. With
        # dither it is still there, in noise.
        time = np.arange(44100) / 44100
        small = 0.3 * (2 / 2 ** 4) * np.sin(2 * np.pi * 441. * time)
        self.assertTrue(np.all(signals.quantize(small, 4) == 0))
        dithered = signals.quantize(small, 4, dither=True, seed=0)
        line = np.abs(np.fft.rfft(dithered))[441] * 2 / 44100
        self.assertAlmostEqual(line, 0.3 * (2 / 2 ** 4), delta=0.003)

    def test_window_trades_leakage_for_the_width_of_the_peak(self):
        # A tone half a line off: the rectangular window reads 3.9 dB
        # low and leaks at -28 dB ten lines away, the Hann window reads
        # 1.42 dB low and is below -60 dB there, and the flat top reads
        # within 0.02 dB. On a line the three read 0 dB.
        for window, peak in (('boxcar', -3.92), ('hann', -1.42),
                             ('flattop', -0.02)):
            lines, level, _, _ = signals.window_spectrum(window, 64, 0.5)
            self.assertAlmostEqual(np.max(level), peak, delta=0.03)
            onLine = signals.window_spectrum(window, 64, 0.)[1]
            self.assertAlmostEqual(np.max(onLine), 0., delta=1e-6)
        far = 16 + 10
        self.assertGreater(signals.window_spectrum('boxcar', 64, 0.5)[1][far],
                           -31.)
        self.assertLess(signals.window_spectrum('hann', 64, 0.5)[1][far],
                        -60.)

    def test_convolution_step_is_one_sample_of_the_convolution(self):
        x = np.array([1., 2., 0., -1.])
        h = np.array([1., 0.5, 0.25])
        full = np.convolve(x, h)
        for n in range(full.size):
            self.assertAlmostEqual(signals.convolution_step(x, h, n)[2],
                                   full[n])
        flipped, product, _ = signals.convolution_step(x, h, 2)
        np.testing.assert_array_equal(flipped, [0.25, 0.5, 1., 0.])


class TestDemos(unittest.TestCase):

    def test_sampling_demo_follows_its_sliders(self):
        demo = signals.SamplingDemo(show=False)
        self.assertEqual(demo.alias, 300.)
        demo.set('frequency', 1300.)
        self.assertEqual(demo.alias, 700.)
        self.assertEqual(demo._sliderWidgets['frequency'].val, 1300.)
        samples, rate = demo.sound()
        self.assertEqual(rate, 44100)
        demo.set(frequency=300., samplingRate=4000.)
        self.assertIn('300 Hz', demo._text.get_text())
        with self.assertRaises(ValueError):
            demo.set('frequency', 1e6)
        with self.assertRaises(ValueError):
            demo.set('colour', 1)
        demo.close()

    def test_slider_and_choice_widgets_drive_the_demo(self):
        # Moving a widget is the same as calling `set`.
        demo = signals.QuantizationDemo(show=False)
        demo._sliderWidgets['bits'].set_val(8)
        self.assertEqual(demo.values['bits'], 8.)
        self.assertAlmostEqual(demo.snr, 49.9, delta=0.5)
        demo._choiceWidgets['dither'].set_active(1)
        self.assertEqual(demo.values['dither'], 'on')
        self.assertAlmostEqual(demo.snr, 49.9 - 4.8, delta=0.5)
        demo.close()

    def test_window_and_convolution_demos(self):
        demo = signals.WindowDemo(show=False, window='hann')
        self.assertAlmostEqual(demo.peak, -1.42, delta=0.03)
        demo.set('offset', 0.)
        self.assertAlmostEqual(demo.peak, 0., delta=1e-6)
        demo.close()
        demo = signals.ConvolutionDemo(show=False)
        demo.set(response='echo', shift=10)
        # x is 1 from 3 to 8; the echo of 0.6 comes 7 samples later.
        self.assertAlmostEqual(demo.value, 0.6)
        demo.close()


if __name__ == '__main__':
    unittest.main()
