"""
Tests for pytta.insitu with a simulated measurement: a loudspeaker 1.25 m
from the surface and a microphone 0.25 m from it, a surface of known
reflection factor, and an unwanted reflection of the room. Each test pins
one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import insitu

FS = 48000
C = 343.
SOURCE, MIC = 1.25, 0.25
N = 8192
FREQ = np.fft.rfftfreq(N, 1 / FS)


def measure(reflection, unwanted=0.5):
    # Spherical waves from a band-limited loudspeaker: the direct sound,
    # the reflection of the surface, and a late reflection of the room.
    b, a = ss.butter(2, [150, 16000], btype='band', fs=FS)
    speaker = ss.freqz(b, a, FREQ, fs=FS)[1]

    def path(distance, factor=1.):
        delay = distance / C + 0.002
        return np.fft.irfft(speaker * factor / distance
                            * np.exp(-2j * np.pi * FREQ * delay), N)

    free = path(SOURCE - MIC)
    surface = free + path(SOURCE + MIC, reflection) \
        + path(6.0, unwanted)
    return surface, free


def band(values, low=500, high=8000):
    return values[(FREQ_R >= low) & (FREQ_R <= high)]


FREQ_R = None


class TestInSitu(unittest.TestCase):

    def test_constant_reflection_factor_is_recovered(self):
        # R = 0.6 gives alpha = 0.64. The reflection travels 1.5 m against
        # 1 m of the direct sound, and without the correction of the path
        # R would come out as 0.4.
        global FREQ_R
        surface, free = measure(0.6)
        FREQ_R, R = insitu.reflection_factor(surface, free, SOURCE, MIC, FS)
        np.testing.assert_allclose(band(np.abs(R)), 0.6, atol=0.01)
        np.testing.assert_allclose(band(np.angle(R)), 0., atol=0.03)
        np.testing.assert_allclose(band(insitu.absorption(R)), 0.64,
                                   atol=0.012)

    def test_reflection_factor_with_magnitude_and_phase(self):
        # A surface that reflects as a low-pass filter at 2 kHz:
        # R = 1 / (1 + j f / 2000).
        global FREQ_R
        surface, free = measure(1 / (1 + 1j * FREQ / 2000.))
        FREQ_R, R = insitu.reflection_factor(surface, free, SOURCE, MIC, FS)
        expected = 1 / (1 + 1j * band(FREQ_R) / 2000.)
        np.testing.assert_allclose(band(R), expected, atol=0.02)

    def test_the_window_removes_the_reflection_of_the_room(self):
        # The same result with and without a reflection that arrives
        # 13 ms after the direct sound.
        global FREQ_R
        FREQ_R, clean = insitu.reflection_factor(*measure(0.6, 0.), SOURCE,
                                                 MIC, FS)
        _, dirty = insitu.reflection_factor(*measure(0.6, 2.), SOURCE, MIC,
                                            FS)
        np.testing.assert_allclose(band(dirty), band(clean), atol=1e-6)

    def test_impedance_and_geometry(self):
        # A rigid surface has R = 1 and no absorption, R = 0 matches the
        # air, and the microphone has to be in front of the loudspeaker.
        self.assertEqual(insitu.absorption(1.), 0.)
        self.assertEqual(insitu.surface_impedance(0.), 1.)
        self.assertAlmostEqual(insitu.surface_impedance(0.5), 3.)
        with self.assertRaises(ValueError):
            insitu.reflection_factor(np.zeros(N), np.zeros(N), 0.25, 1.25,
                                     FS)


if __name__ == '__main__':
    unittest.main()
