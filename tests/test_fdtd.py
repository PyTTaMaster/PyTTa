"""
Tests for pytta.fdtd, against travel times, modes and reflection. Each
test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import fdtd

DX = 0.05


def arrival(signal, time, fraction=0.1):
    # Instant at which the signal first reaches a fraction of its
    # highest value.
    envelope = np.abs(signal)
    return time[np.argmax(envelope >= fraction * np.max(envelope))]


def delay(first, second, timeStep):
    # Delay between two signals, from the peak of their correlation.
    correlation = np.correlate(second, first, 'full')
    peak = int(np.argmax(correlation))
    below, top, above = correlation[peak - 1:peak + 2]
    peak += 0.5 * (below - above) / (below - 2 * top + above)
    return (peak - (first.size - 1)) * timeStep


class TestFDTD(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_sound_travels_at_the_speed_of_sound(self):
        # Two listeners 2 m and 4 m from the source, in a room large
        # enough for no reflection to arrive first.
        dt = fdtd.time_step(DX)
        self.assertAlmostEqual(dt, 0.9 * DX / (343. * np.sqrt(2.)))
        result = fdtd.simulate((240, 240), DX, 420, (120, 120),
                               receivers=[(160, 120), (200, 120)])
        between = delay(result['receivers'][:, 0], result['receivers'][:, 1],
                        dt)
        self.assertAlmostEqual(2. / between, 343., delta=343. * 0.03)
        # A line source in a plane: the pressure falls with the square
        # root of the distance, 3 dB for twice as far.
        ratio = np.max(np.abs(result['receivers'][:, 0])) \
            / np.max(np.abs(result['receivers'][:, 1]))
        self.assertAlmostEqual(20 * np.log10(ratio), 3., delta=0.6)

    def test_room_rings_at_its_modes(self):
        # 4 m by 3 m with rigid walls: modes at (c/2)((nx/4)^2 +
        # (ny/3)^2)^(1/2): 42.9, 57.2, 71.5, 85.8 Hz. Source and
        # listener in corners, where every mode is strong.
        dt = fdtd.time_step(DX)
        steps = 12000
        result = fdtd.simulate((80, 60), DX, steps, (1, 1),
                               fdtd.pulse(steps, dt, 80.),
                               receivers=[(78, 58)])
        signal = result['receivers'][:, 0] * np.hanning(steps)
        spectrum = np.abs(np.fft.rfft(signal, 8 * steps))
        frequency = np.fft.rfftfreq(8 * steps, dt)
        for expected in (42.875, 57.167, 71.458, 85.75):
            near = (frequency > expected - 4) & (frequency < expected + 4)
            self.assertAlmostEqual(frequency[near][np.argmax(spectrum[near])],
                                   expected, delta=0.6)

    def test_rigid_walls_keep_the_sound_and_absorbing_ones_let_it_go(self):
        steps = 1500
        rigid = fdtd.simulate((80, 60), DX, steps, (40, 30),
                              receivers=[(20, 20)])
        open_ = fdtd.simulate((80, 60), DX, steps, (40, 30),
                              receivers=[(20, 20)], admittance=1.)
        late = slice(1000, None)
        level = 10 * np.log10(np.mean(open_['receivers'][late]**2)
                              / np.mean(rigid['receivers'][late]**2))
        self.assertLess(level, -20.)
        # Only the wall at x = 0 absorbing: less than all rigid, more
        # than all absorbing.
        one = fdtd.simulate((80, 60), DX, steps, (40, 30),
                            receivers=[(20, 20)], admittance=(1., 0., 0., 0.))
        middle = np.mean(one['receivers'][late]**2)
        self.assertLess(middle, np.mean(rigid['receivers'][late]**2))
        self.assertGreater(middle, np.mean(open_['receivers'][late]**2))
        # Stable for a long run at any admittance, and no other value
        # is taken.
        for beta in (0., 0.3, 0.7, 1.):
            long_ = fdtd.simulate((40, 30), DX, 6000, (20, 15),
                                  receivers=[(5, 5)], admittance=beta)
            self.assertLess(np.max(np.abs(long_['receivers'][-500:])), 1.)
        with self.assertRaises(ValueError):
            fdtd.simulate((40, 30), DX, 10, (20, 15), admittance=1.5)

    def test_barrier_casts_a_shadow(self):
        # A wall across most of the room between source and listener,
        # with absorbing outer walls: the first arrival goes around its
        # edge, later and weaker.
        solid = np.zeros((120, 80), dtype=bool)
        solid[58:61, :60] = True
        options = dict(receivers=[(100, 20)], admittance=1.)
        free = fdtd.simulate((120, 80), DX, 500, (20, 20), **options)
        shadow = fdtd.simulate((120, 80), DX, 500, (20, 20), solid=solid,
                               **options)
        self.assertLess(np.max(np.abs(shadow['receivers'])),
                        0.5 * np.max(np.abs(free['receivers'])))
        # Around the edge: 2 x (2^2 + 2^2)^(1/2) = 5.66 m against 4 m,
        # which is 4.8 ms more.
        late = arrival(shadow['receivers'][:, 0], shadow['time']) \
            - arrival(free['receivers'][:, 0], free['time'])
        self.assertAlmostEqual(late, 0.0048, delta=0.0008)
        self.assertTrue(np.all(shadow['pressure'][solid] == 0.))

    def test_panel_shows_each_scene(self):
        panel = fdtd.FDTDPanel(show=False)
        heard = np.max(np.abs(panel.result['receivers']))
        panel.set(scene='barrier', time=15.)
        self.assertLess(np.max(np.abs(panel.result['receivers'][:300])),
                        heard)
        for scene in ('two openings', 'absorbing walls'):
            panel.set(scene=scene)
            self.assertTrue(np.all(np.isfinite(panel.result['pressure'])))


if __name__ == '__main__':
    unittest.main()
