"""
Tests for pytta.edu.auralization, the image source model and the
convolution. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import auralization

FS = 44100
ROOM = (8., 6., 3.)
SOURCE, RECEIVER = (2., 3., 1.5), (5., 3., 1.5)


class TestAuralization(unittest.TestCase):

    def test_direct_sound_and_first_reflections(self):
        # 3 m apart: the direct sound arrives after 3 / 343 s with the
        # amplitude 1 / (4 pi 3). The floor and the ceiling, both 1.5 m
        # away, reflect over (3^2 + 3^2)^(1/2) = 4.243 m with the factor
        # (1 - 0.36)^(1/2) = 0.8 each.
        ir = auralization.image_source_ir(ROOM, SOURCE, RECEIVER, 0.36, FS,
                                          0.05)
        direct = int(round(3. / 343. * FS))
        self.assertEqual(np.flatnonzero(ir)[0], direct)
        self.assertAlmostEqual(ir[direct], 1 / (4 * np.pi * 3.))
        reflected = int(round(np.sqrt(18.) / 343. * FS))
        self.assertAlmostEqual(ir[reflected],
                               2 * 0.8 / (4 * np.pi * np.sqrt(18.)))

    def test_a_room_that_absorbs_everything_has_only_the_direct_sound(self):
        ir = auralization.image_source_ir(ROOM, SOURCE, RECEIVER, 1., FS,
                                          0.2)
        self.assertEqual(np.count_nonzero(ir), 1)

    def test_more_absorption_gives_a_shorter_decay(self):
        # T20 of the model against 0.161 V / (-S ln(1 - alpha)): of that
        # order, and shorter with more absorption. The mirrors of the
        # model make it longer than the formula.
        times = []
        for alpha in (0.2, 0.5):
            ir = auralization.image_source_ir(ROOM, SOURCE, (5., 3.4, 1.2),
                                              alpha, 22050, 0.9)
            T = auralization.decay_time(ir, 22050)
            eyring = 0.161 * 144 / (-180 * np.log(1 - alpha))
            print(f'\n  alpha {alpha}: model {T:.2f} s, Eyring {eyring:.2f} s')
            self.assertTrue(0.8 * eyring < T < 2.5 * eyring)
            times.append(T)
        self.assertLess(times[1], 0.6 * times[0])

    def test_decay_time_of_an_exponential(self):
        t = np.arange(FS) / FS
        rng = np.random.default_rng(0)
        ir = rng.standard_normal(FS) * 10 ** (-3 * t / 0.5)
        self.assertAlmostEqual(auralization.decay_time(ir, FS), 0.5,
                               delta=0.03)

    def test_auralize_is_a_convolution(self):
        # A response with a direct sound and one echo: the dry sound and
        # a copy of it, later and weaker.
        dry = np.array([1., -2., 3.])
        ir = np.array([1., 0., 0., 0.5])
        np.testing.assert_allclose(
            auralization.auralize(dry, ir, normalize=False),
            [1., -2., 3., 0.5, -1., 1.5], atol=1e-12)
        self.assertAlmostEqual(np.max(np.abs(auralization.auralize(dry,
                                                                   ir))), 0.5)

    def test_demonstration(self):
        signal = auralization.dry_signal(22050)
        self.assertAlmostEqual(np.max(np.abs(signal)), 0.5)
        demo = auralization.AuralizationDemo(show=False)
        live = demo.reverberationTime
        room, rate = demo.sound()
        self.assertEqual(rate, 22050)
        self.assertGreater(room.size, signal.size)
        demo.set('alpha', 0.8)
        self.assertLess(demo.reverberationTime, 0.5 * live)
        demo.set('listen', 'dry')
        np.testing.assert_array_equal(demo.sound()[0], signal)
        demo.close()
        with self.assertRaises(ValueError):
            auralization.image_source_ir(ROOM, (9., 1., 1.), RECEIVER)


if __name__ == '__main__':
    unittest.main()
