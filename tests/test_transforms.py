"""
Tests for pytta.transforms. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

from pytta import transforms

FS = 8192


class TestTransforms(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_walsh_hadamard_of_a_square_wave_is_one_coefficient(self):
        # A square wave with a period of 16 samples in 64: it changes
        # sign 7 times, and is the Walsh function number 7.
        square = np.where((np.arange(64) % 16) < 8, 1., -1.)
        coefficients = transforms.walsh_hadamard(square)
        expected = np.zeros(64)
        expected[7] = 1.
        np.testing.assert_allclose(coefficients, expected, atol=1e-12)
        # A sine needs many of them.
        sine = np.sin(2 * np.pi * np.arange(64) / 16)
        self.assertGreater(
            np.count_nonzero(np.abs(transforms.walsh_hadamard(sine)) > 0.01),
            3)

    def test_walsh_hadamard_inverts_and_keeps_the_energy(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(256)
        for ordered in (True, False):
            c = transforms.walsh_hadamard(x, ordered=ordered)
            self.assertAlmostEqual(np.sum(c**2) * 256, np.sum(x**2))
        natural = transforms.walsh_hadamard(x, ordered=False)
        np.testing.assert_allclose(
            256 * transforms.walsh_hadamard(natural, ordered=False), x)
        # The sign changes of the rows are each number once.
        np.testing.assert_array_equal(np.sort(transforms.sequency(16)),
                                      np.arange(16))
        with self.assertRaises(ValueError):
            transforms.walsh_hadamard(np.ones(100))

    def test_cepstrum_finds_a_pitch_and_an_echo(self):
        # Pulses every 10 ms: a peak at 10 ms. Noise with an echo at
        # 25 ms: a peak at 25 ms.
        pulses = np.zeros(FS)
        pulses[::round(0.010 * FS)] = 1.
        pulses = ss.lfilter([1.], [1., -0.9], pulses)
        quefrency, c = transforms.cepstrum(pulses, FS)
        search = quefrency > 0.004
        self.assertAlmostEqual(quefrency[search][np.argmax(c[search])],
                               0.010, delta=2e-4)
        rng = np.random.default_rng(1)
        noise = rng.standard_normal(FS)
        shift = round(0.025 * FS)
        echoed = noise.copy()
        echoed[shift:] += 0.5 * noise[:-shift]
        quefrency, c = transforms.cepstrum(echoed, FS)
        search = quefrency > 0.004
        self.assertAlmostEqual(quefrency[search][np.argmax(c[search])],
                               0.025, delta=2e-4)

    def test_hilbert_separates_envelope_and_frequency(self):
        time = np.arange(FS) / FS
        modulation = 1 + 0.5 * np.sin(2 * np.pi * 8 * time)
        x = modulation * np.sin(2 * np.pi * 512 * time)
        np.testing.assert_allclose(transforms.envelope(x), modulation,
                                   atol=0.01)
        frequency = transforms.instantaneous_frequency(x, FS)
        np.testing.assert_allclose(frequency[100:-100], 512., atol=1.)
        # A chirp from 200 to 800 Hz in one second passes 500 Hz in the
        # middle.
        chirp = ss.chirp(time, 200., 1., 800.)
        self.assertAlmostEqual(
            transforms.instantaneous_frequency(chirp, FS)[FS // 2], 500.,
            delta=5.)

    def test_wavelet_follows_a_tone_and_a_chirp(self):
        time = np.arange(FS) / FS
        frequencies = np.array([250., 500., 1000.])
        W = np.abs(transforms.wavelet(np.sin(2 * np.pi * 500 * time), FS,
                                      frequencies))
        self.assertEqual(W.shape, (3, FS))
        self.assertAlmostEqual(W[1, FS // 2], 1., delta=0.01)
        self.assertLess(W[0, FS // 2], 0.01)
        chirp = ss.chirp(time, 200., 1., 1200.)
        W = np.abs(transforms.wavelet(chirp, FS, frequencies))
        # 250, 500 and 1000 Hz are passed at 0.05, 0.3 and 0.8 s.
        np.testing.assert_allclose(np.argmax(W, axis=1) / FS,
                                   [0.05, 0.3, 0.8], atol=0.02)

    def test_panel_shows_each_transform(self):
        panel = transforms.TransformsPanel(show=False)
        for kind in ('Hilbert', 'cepstrum', 'Walsh-Hadamard', 'wavelet',
                     'Fourier'):
            panel.set(transform=kind)
            self.assertIsNotNone(panel.result)
        # The echo of the panel is found by its cepstrum.
        panel.set(signal='tone with echo', transform='cepstrum', delay=30.)
        quefrency = np.arange(panel.result.size) / panel.samplingRate
        search = quefrency > 0.005
        self.assertAlmostEqual(
            quefrency[search][np.argmax(panel.result[search])], 0.030,
            delta=3e-4)
        # The square wave of the panel is one Walsh function.
        panel.set(signal='square wave', transform='Walsh-Hadamard',
                  frequency=256.)
        self.assertEqual(np.count_nonzero(np.abs(panel.result) > 1e-9), 1)


if __name__ == '__main__':
    unittest.main()
