"""
Tests for pytta.edu.waves. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import waves


class TestWaves(unittest.TestCase):

    def test_tube_resonances_by_its_ends(self):
        # 1 m with c = 343 m/s: 171.5 Hz and its multiples with like ends,
        # 85.75 Hz and its odd multiples with one end closed.
        np.testing.assert_allclose(waves.tube_modes(1., 'open-open', 3),
                                   [171.5, 343., 514.5])
        np.testing.assert_allclose(waves.tube_modes(1., 'closed-open', 3),
                                   [85.75, 257.25, 428.75])
        # Highest pressure at a closed end and none at an open one.
        ends = np.array([0., 1.])
        np.testing.assert_allclose(
            np.abs(waves.tube_mode_shape(ends, 1., 2, 'closed-closed')),
            [1., 1.])
        np.testing.assert_allclose(
            waves.tube_mode_shape(ends, 1., 2, 'closed-open'), [1., 0.],
            atol=1e-12)
        np.testing.assert_allclose(
            waves.tube_mode_shape(ends, 1., 2, 'open-open'), [0., 0.],
            atol=1e-12)

    def test_two_sources_add_and_cancel_by_their_path_difference(self):
        # 343 Hz has a wavelength of 1 m. With the sources 1 m apart, far
        # away the paths differ by half a wavelength at 30 degrees from
        # the axis, where they cancel, and by nothing on the axis.
        angle = np.radians(30.)
        far = 200.
        onAxis = abs(waves.two_source_field(far, 0., 1., 343.))
        atNull = abs(waves.two_source_field(far * np.cos(angle),
                                            far * np.sin(angle), 1., 343.))
        self.assertAlmostEqual(onAxis, 2 / far, delta=1e-5)
        self.assertLess(atNull, 0.01 * onAxis)
        inverted = abs(waves.two_source_field(far, 0., 1., 343., np.pi))
        self.assertLess(inverted, 1e-9)

    def test_doppler_shift_ahead_and_behind(self):
        # At a tenth of the speed of sound: f / 0.9 ahead, f / 1.1 behind.
        self.assertAlmostEqual(waves.doppler_frequency(900., 34.3), 1000.)
        self.assertAlmostEqual(waves.doppler_frequency(1100., -34.3), 1000.)
        with self.assertRaises(ValueError):
            waves.doppler_frequency(1000., 343.)

    def test_passby_goes_from_the_high_to_the_low_frequency(self):
        # Far before and far after, the frequencies are those of a source
        # coming straight on and going straight away, and at the closest
        # point the frequency is that of the source.
        signal, heard = waves.doppler_passby(400., 34.3, distance=5.,
                                             duration=40.)
        self.assertAlmostEqual(heard[100], 400 / 0.9, delta=0.5)
        self.assertAlmostEqual(heard[-100], 400 / 1.1, delta=0.5)
        middle = heard.size // 2 + int(5. / 343. * 44100)
        self.assertAlmostEqual(heard[middle], 400., delta=0.5)
        self.assertLessEqual(np.max(np.abs(signal)), 1.)

    def test_room_mode_frequencies(self):
        # 5 m by 4 m: 34.3 Hz for (1, 0) and 54.9 Hz for (1, 1).
        self.assertAlmostEqual(waves.room_mode_frequency((1, 0), (5., 4.)),
                               34.3)
        self.assertAlmostEqual(waves.room_mode_frequency((1, 1), (5., 4.)),
                               54.91, places=2)
        self.assertEqual(waves.beat_frequency(440., 444.), 4.)

    def test_demonstrations(self):
        demo = waves.StandingWaveDemo(show=False)
        self.assertAlmostEqual(demo.frequency, 171.5)
        demo.set(ends='closed-open', mode=2)
        self.assertAlmostEqual(demo.frequency, 257.25)
        demo.close()
        demo = waves.BeatsDemo(show=False)
        self.assertEqual(demo.beats, 4.)
        demo.close()
        demo = waves.InterferenceDemo(show=False, frequency=343., spacing=1.)
        self.assertAlmostEqual(demo.firstNull, 30.)
        self.assertEqual(np.max(demo.level()), 0.)
        demo.set('spacing', 0.3)
        self.assertTrue(np.isnan(demo.firstNull))
        demo.close()
        demo = waves.DopplerDemo(show=False, speed=35., frequency=400.)
        self.assertGreater(demo.ahead, 400.)
        self.assertLess(demo.behind, 400.)
        self.assertEqual(demo.sound()[1], 44100)
        demo.close()
        demo = waves.RoomModeDemo(show=False)
        self.assertAlmostEqual(demo.frequency, 34.3)
        demo.set(nx=1, ny=1)
        self.assertAlmostEqual(demo.frequency, 54.91, places=2)
        demo.close()


if __name__ == '__main__':
    unittest.main()
