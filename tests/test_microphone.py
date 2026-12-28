"""
Tests for pytta.microphone, the frequency response correction of a
microphone. Each test pins one rule.
"""
import os
import tempfile
import unittest

import numpy as np
import scipy.signal as ss

from pytta import microphone

FS = 16000


class TestMicrophone(unittest.TestCase):

    def test_file_with_comments_is_read_and_written_back(self):
        text = ('"Sens Factor =-1.378dB, SERNO: 0000000"\n'
                '* comment\n'
                'Freq(Hz)\tSPL(dB)\n'
                '1000.0\t0.00\n'
                '20.0, -0.80\n'
                '10000.0;1.50\n')
        with tempfile.TemporaryDirectory() as folder:
            name = os.path.join(folder, 'mic.txt')
            with open(name, 'w') as file:
                file.write(text)
            curve = microphone.read_curve(name)
            np.testing.assert_allclose(curve['frequency'],
                                       [20., 1000., 10000.])
            np.testing.assert_allclose(curve['level'], [-0.8, 0., 1.5])
            self.assertIsNone(curve['phase'])
            self.assertEqual(curve['sensitivity'], -1.378)
            microphone.write_curve(name, curve['frequency'], curve['level'],
                                   phase=[5., 0., -30.])
            again = microphone.read_curve(name)
            np.testing.assert_allclose(again['level'], curve['level'])
            np.testing.assert_allclose(again['phase'], [5., 0., -30.])

    def test_interpolation_is_linear_in_log_frequency_and_held_outside(self):
        curve = {'frequency': [100., 10000.], 'level': [0., 2.]}
        np.testing.assert_allclose(
            microphone.interpolate(curve, [0., 50., 1000., 20000.]),
            [0., 0., 1., 2.], atol=1e-12)

    def test_correction_is_the_opposite_of_the_response(self):
        # A microphone 6,02 dB too strong at 1 kHz: the tone is halved.
        # One 40 dB too weak at 4 kHz gets only the 20 dB allowed.
        curve = {'frequency': [500., 1000., 2000., 4000., 8000.],
                 'level': [0., 6.0206, 0., -40., 0.], 'phase': None}
        time = np.arange(FS) / FS
        tones = np.column_stack([np.sin(2 * np.pi * 1000 * time),
                                 np.sin(2 * np.pi * 4000 * time)])
        corrected = microphone.apply_curve(tones, curve, FS)
        self.assertEqual(corrected.shape, tones.shape)
        np.testing.assert_allclose(np.max(np.abs(corrected), axis=0),
                                   [0.5, 10.], rtol=1e-3)

    def test_phase_of_the_curve_is_taken_out(self):
        # A microphone that turns 1 kHz by 90 degrees: the sine comes
        # back as the cosine it would be without the turn.
        curve = {'frequency': [100., 8000.], 'level': [0., 0.],
                 'phase': [90., 90.]}
        time = np.arange(FS) / FS
        corrected = microphone.apply_curve(
            np.sin(2 * np.pi * 1000 * time + np.pi / 2), curve, FS)
        np.testing.assert_allclose(corrected,
                                   np.sin(2 * np.pi * 1000 * time),
                                   atol=1e-9)

    def test_comparison_gives_the_response_of_the_second_microphone(self):
        # The microphone under test is the reference one through a known
        # filter, with 3 dB less sensitivity.
        rng = np.random.default_rng(0)
        field = rng.standard_normal(60 * FS)
        b, a = ss.butter(1, 2000, fs=FS)
        test = 10**(-3 / 20) * ss.lfilter(b, a, field)
        curve = microphone.comparison_curve(field, test, FS, minFreq=100.)
        _, response = ss.freqz(b, a, curve['frequency'], fs=FS)
        # The band level of a sloping response sits a little off the
        # value at the centre, hence 0,3 dB.
        np.testing.assert_allclose(curve['level'],
                                   20 * np.log10(np.abs(response)) - 3,
                                   atol=0.3)
        # The first exact centre at or above 100 Hz is 125 Hz.
        self.assertAlmostEqual(curve['frequency'][0], 125.)


if __name__ == '__main__':
    unittest.main()
