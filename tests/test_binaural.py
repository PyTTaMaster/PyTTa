"""
Tests for pytta.binaural. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import binaural

FS = 44100


class TestBinaural(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_itd_of_a_sphere(self):
        # From the side: (0.0875 / 343)(pi / 2 + 1) = 656 us. From the
        # front: none.
        self.assertAlmostEqual(float(binaural.woodworth_itd(90.)), 656e-6,
                               delta=1e-6)
        self.assertEqual(float(binaural.woodworth_itd(0.)), 0.)
        self.assertAlmostEqual(float(binaural.woodworth_itd(-30.)),
                               -float(binaural.woodworth_itd(30.)))

    def test_cues_read_from_the_responses_of_the_sphere(self):
        for azimuth in (15., 45., 80.):
            left, right = binaural.spherical_head_hrir(azimuth, FS)
            # The delay of the model is that of Woodworth; the shadow
            # filter adds its own, larger at the far ear.
            self.assertAlmostEqual(binaural.itd(left, right, FS),
                                   float(binaural.woodworth_itd(azimuth)),
                                   delta=120e-6)
            self.assertGreater(binaural.itd(left, right, FS),
                               float(binaural.woodworth_itd(azimuth)) - 5e-6)
        # The level difference grows with frequency and with the angle.
        left, right = binaural.spherical_head_hrir(80., FS)
        low = binaural.ild(left, right, FS, (200., 500.))
        high = binaural.ild(left, right, FS, (4000., 8000.))
        self.assertGreater(high, low + 6.)
        self.assertGreater(low, 0.)
        left, right = binaural.spherical_head_hrir(20., FS)
        self.assertLess(binaural.ild(left, right, FS, (4000., 8000.)), high)

    def test_front_is_the_same_at_both_ears_and_sides_mirror(self):
        left, right = binaural.spherical_head_hrir(0., FS)
        np.testing.assert_allclose(left, right, atol=1e-12)
        self.assertAlmostEqual(binaural.itd(left, right, FS), 0.)
        a = binaural.spherical_head_hrir(40., FS)
        b = binaural.spherical_head_hrir(-40., FS)
        np.testing.assert_allclose(a[0], b[1], atol=1e-12)
        np.testing.assert_allclose(a[1], b[0], atol=1e-12)

    def test_render_puts_the_responses_on_the_two_channels(self):
        left, right = binaural.spherical_head_hrir(60., FS)
        impulse = np.zeros(64)
        impulse[0] = 1.
        stereo = binaural.render(impulse, left, right)
        self.assertEqual(stereo.shape, (64 + 255, 2))
        np.testing.assert_allclose(stereo[:256, 0], left, atol=1e-12)
        np.testing.assert_allclose(stereo[:256, 1], right, atol=1e-12)
        np.testing.assert_allclose(binaural.pan(impulse, 60., FS), stereo)

    def test_interpolation_moves_the_delay_and_does_not_comb(self):
        # Half way between the far-ear responses of 30 and 70 degrees:
        # the delay is half way, and the spectrum stays smooth, where a
        # plain mix of the two has a comb filter.
        first = binaural.spherical_head_hrir(30., FS)[0]
        second = binaural.spherical_head_hrir(70., FS)[0]
        middle = binaural.interpolate_hrir(first, second, 0.5, FS)
        whole = binaural._lag(first, second)
        self.assertGreater(whole, 4.)
        self.assertAlmostEqual(binaural._lag(first, middle), 0.5 * whole,
                               delta=0.2)
        plain = 0.5 * (first + second)
        inside = slice(10, 100)

        def ripple(response):
            level = 20 * np.log10(np.abs(np.fft.rfft(response)))[inside]
            return np.max(np.abs(np.diff(level, 2)))
        self.assertLess(ripple(middle), 0.3 * ripple(plain))
        np.testing.assert_allclose(
            binaural.interpolate_hrir(first, second, 0., FS), first,
            atol=1e-9)

    def test_panel_follows_the_direction(self):
        panel = binaural.BinauralPanel(show=False)
        self.assertGreater(panel.itd, 300e-6)
        self.assertGreater(panel.ild, 5.)
        panel.set(azimuth=-45.)
        self.assertLess(panel.itd, -300e-6)
        self.assertLess(panel.ild, -5.)
        stereo, rate = panel.sound()
        self.assertEqual(stereo.shape[1], 2)
        # The left ear is the louder one for a source on the left.
        self.assertGreater(np.sum(stereo[:, 0]**2), np.sum(stereo[:, 1]**2))


if __name__ == '__main__':
    unittest.main()
