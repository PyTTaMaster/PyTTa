"""
Tests for pytta.audiometry, with the procedure of ISO 8253-1. Each test
pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

from pytta import audiometry


class TestAudiometry(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_steps_of_the_ascending_method(self):
        # A listener who hears from 22 dB up, always. From 40 dB: heard;
        # 30 heard, 20 not, 25 heard (first ascent); 15 not, 20 not, 25
        # heard; and once more. Three responses at 25 dB in three
        # ascents: 25 dB HL, the first 5 dB step above the 22 dB.
        result = audiometry.ascending_method(lambda level: level >= 22.)
        self.assertEqual(result['threshold'], 25.)
        self.assertEqual(result['levels'][:7],
                         [40., 30., 20., 25., 15., 20., 25.])
        self.assertEqual(result['ascents'], [25., 25., 25.])
        self.assertTrue(result['reliable'])
        # Down by 10 dB and up by 5 dB, and nothing else.
        steps = set(np.diff(result['levels']))
        self.assertEqual(steps, {-10., 5.})

    def test_start_below_the_threshold_goes_up_first(self):
        result = audiometry.ascending_method(lambda level: level >= 58.,
                                             start=20.)
        self.assertEqual(result['threshold'], 60.)
        self.assertEqual(result['levels'][:9],
                         [20., 25., 30., 35., 40., 45., 50., 55., 60.])

    def test_shortened_version_needs_fewer_tones(self):
        full = audiometry.ascending_method(lambda level: level >= 22.)
        short = audiometry.ascending_method(lambda level: level >= 22.,
                                            shortened=True)
        self.assertEqual(short['threshold'], 25.)
        self.assertEqual(short['ascents'], [25., 25.])
        self.assertLess(len(short['levels']), len(full['levels']))

    def test_no_response_at_the_limit_of_the_audiometer(self):
        result = audiometry.ascending_method(lambda level: False)
        self.assertIsNone(result['threshold'])
        self.assertEqual(result['levels'][-1], 120.)

    def test_inconsistent_listener_is_found_within_one_step(self):
        # 200 listeners with a threshold of 37 dB and 2 dB of spread:
        # the procedure gives 40 dB on average, since it reads the first
        # 5 dB step at which the tone is mostly heard, and stays within
        # 5 dB of it nine times in ten.
        found = np.array([audiometry.ascending_method(
            audiometry.simulated_listener(37., 2., seed=seed))['threshold']
            for seed in range(200)])
        self.assertAlmostEqual(np.mean(found), 39., delta=1.5)
        self.assertGreater(np.mean(np.abs(found - 40.) <= 5.), 0.9)

    def test_average_and_attenuation_by_an_audiogram(self):
        f = audiometry.FREQUENCIES
        sloping = audiometry.SHAPES['sloping, as with age']
        # (15 + 20 + 35 + 55) / 4.
        self.assertEqual(audiometry.pure_tone_average(f, sloping), 31.25)
        self.assertAlmostEqual(audiometry.pure_tone_average(
            f, sloping, (500., 1000., 2000.)), 70. / 3)
        with self.assertRaises(ValueError):
            audiometry.pure_tone_average(f, sloping, (750.,))
        taps = audiometry.hearing_loss_filter(f, sloping, 32000)
        _, response = ss.freqz(taps, 1, [500., 4000.], fs=32000)
        np.testing.assert_allclose(-20 * np.log10(np.abs(response)),
                                   [15., 55.], atol=1.)

    def test_panel_measures_the_audiogram_of_its_listener(self):
        panel = audiometry.AudiometryPanel(show=False, spread=0.)
        true = np.array(audiometry.SHAPES['normal'], dtype=float)
        # A consistent listener is read at the first 5 dB step at or
        # above the true threshold.
        np.testing.assert_array_equal(panel.thresholds,
                                      5 * np.ceil(true / 5))
        panel.set(hearing='notch at 4 kHz, as with noise')
        self.assertEqual(panel.thresholds[6], 55.)
        many = panel.presentations
        panel.set(method='two of three')
        self.assertLess(panel.presentations, many)
        # The audiogram is drawn with the level growing downward.
        low, high = panel.audiogramAxes.get_ylim()
        self.assertGreater(low, high)


if __name__ == '__main__':
    unittest.main()
