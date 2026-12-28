"""
Tests for pytta.noisemap, against the attenuations of ISO 9613-2 in
pytta.iso9613_2. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import iso9613_2, noisemap

# Power in the 1 kHz band only, where the A-weighting is 0 dB.
TONE = np.array([-200., -200., -200., -200., 100., -200., -200., -200.])


class TestNoiseMap(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_one_source_over_hard_ground(self):
        # 100 dB at 1 kHz, 100 m away over hard ground, source and
        # receiver 2 m high: 100 - 51.0 (spreading) - 0.5 (air) + 3.0
        # (ground) = 51.5 dB(A).
        level, bands = noisemap.receiver_level(
            [noisemap.source((0., 0., 2.), TONE)], (100., 0., 2.),
            groundFactor=0.)
        self.assertAlmostEqual(level, 51.5, delta=0.05)
        self.assertAlmostEqual(bands[4], 51.5, delta=0.05)
        # One value of power for every band is accepted.
        self.assertEqual(noisemap.source((0., 0., 2.), 90.)
                         ['powerLevels'].tolist(), [90.] * 8)

    def test_sources_add_in_energy(self):
        one = [noisemap.source((0., 10., 2.), TONE)]
        two = one + [noisemap.source((0., -10., 2.), TONE)]
        receiver = (80., 0., 2.)
        self.assertAlmostEqual(
            noisemap.receiver_level(two, receiver)[0]
            - noisemap.receiver_level(one, receiver)[0], 3.01, delta=0.01)

    def test_map_falls_with_the_distance_and_is_symmetric(self):
        x = np.array([-80., -40., -20., 20., 40., 80.])
        levels = noisemap.noise_map([noisemap.source((0., 0., 2.), TONE)],
                                    x, [0.], groundFactor=0.)
        self.assertEqual(levels.shape, (1, 6))
        np.testing.assert_allclose(levels[0, :3], levels[0, :2:-1])
        # Twice as far: 6 dB of spreading and a little of the air.
        self.assertAlmostEqual(levels[0, 3] - levels[0, 4], 6.1, delta=0.1)
        self.assertAlmostEqual(levels[0, 4] - levels[0, 5], 6.2, delta=0.1)

    def test_barrier_screens_only_what_it_crosses(self):
        sources = [noisemap.source((0., 0., 1.), TONE)]
        screen = noisemap.barrier((20., -10.), (20., 10.), 4.)
        behind, around = (60., 0., 1.5), (60., 60., 1.5)
        options = dict(groundFactor=0.)
        free = noisemap.receiver_level(sources, behind, **options)[0]
        screened = noisemap.receiver_level(sources, behind,
                                           barriers=[screen], **options)[0]
        # The attenuation is that of ISO 9613-2 for the path over the
        # top: D_z, the ground effect being cancelled.
        d = np.sqrt(60.**2 + 0.5**2)
        dss, dsr = np.sqrt(20.**2 + 3.**2), np.sqrt(40.**2 + 2.5**2)
        Agr = iso9613_2.ground(60., 1., 1.5, 0., 0., 0.)
        expected = iso9613_2.barrier(
            iso9613_2.path_difference(dss, dsr, d), dss, dsr, d, Agr=Agr)[4]
        self.assertAlmostEqual(free - screened, expected, delta=0.01)
        self.assertGreater(free - screened, 10.)
        # A receiver that sees the source past the end of the barrier.
        self.assertEqual(
            noisemap.receiver_level(sources, around, barriers=[screen],
                                    **options)[0],
            noisemap.receiver_level(sources, around, **options)[0])
        # A very high barrier stops at the limit of the standard.
        high = noisemap.barrier((20., -10.), (20., 10.), 40.)
        limit = free - noisemap.receiver_level(sources, behind,
                                               barriers=[high], **options)[0]
        self.assertLessEqual(limit, 20. - Agr[4] + 0.01)

    def test_panel_shows_what_the_barrier_does(self):
        panel = noisemap.NoiseMapPanel(show=False)
        self.assertEqual(panel.levels.shape, (16, 24))
        gain = panel.withoutBarrier - panel.atHouse
        self.assertGreater(gain, 5.)
        panel.set(height=8.)
        self.assertGreater(panel.withoutBarrier - panel.atHouse, gain)
        panel.set(height=0.)
        self.assertEqual(panel.atHouse, panel.withoutBarrier)
        # 10 dB more power, 10 dB more everywhere.
        before = panel.levels.copy()
        panel.set(power=110.)
        np.testing.assert_allclose(panel.levels - before, 10.)


if __name__ == '__main__':
    unittest.main()
