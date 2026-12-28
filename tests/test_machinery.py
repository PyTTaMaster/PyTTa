"""
Tests for pytta.machinery. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import machinery

FS = 8192


def run_up(seconds=8., first=10., last=40.):
    time = np.arange(int(seconds * FS)) / FS
    speed = np.linspace(first, last, time.size)
    turns = np.cumsum(speed) / FS
    return time, speed, turns


class TestMachinery(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_speed_from_the_pulses_of_a_tachometer(self):
        time, speed, turns = run_up()
        tacho = (np.mod(turns, 1.) < 0.1).astype(float)
        instants, found = machinery.speed_from_tacho(tacho, FS)
        np.testing.assert_allclose(found, np.interp(instants, time, speed),
                                   rtol=0.01)
        # Four pulses for each turn give the same speed.
        tacho = (np.mod(4 * turns, 1.) < 0.3).astype(float)
        instants, found = machinery.speed_from_tacho(tacho, FS,
                                                     pulsesPerRev=4)
        np.testing.assert_allclose(found, np.interp(instants, time, speed),
                                   rtol=0.02)
        with self.assertRaises(ValueError):
            machinery.speed_from_tacho(np.zeros(100), FS)

    def test_order_tracking_turns_a_sweeping_order_into_one_line(self):
        # Order 2 with amplitude 1 and order 3.5 with 0.4, from 10 to
        # 40 turns per second: in the ordinary spectrum they are spread
        # from 20 to 140 Hz, in the order spectrum they are two lines.
        time, speed, turns = run_up()
        signal = np.sin(4 * np.pi * turns) + 0.4 * np.sin(7 * np.pi * turns)
        tracked = machinery.order_track(signal, FS, speed)
        # An even number of turns, for order 3.5 to fall on a line.
        tracked = tracked[:(tracked.size // 128) * 128]
        order, amplitude = machinery.order_spectrum(tracked)
        self.assertAlmostEqual(amplitude[np.argmin(np.abs(order - 2.))], 1., delta=0.01)
        self.assertAlmostEqual(amplitude[np.argmin(np.abs(order - 3.5))], 0.4, delta=0.01)
        self.assertLess(amplitude[np.argmin(np.abs(order - 3.))], 0.01)
        plain = 2 * np.abs(np.fft.rfft(signal)) / signal.size
        self.assertLess(np.max(plain), 0.1)

    def test_speed_map_puts_an_order_on_a_slanted_line(self):
        time, speed, turns = run_up()
        frequency, blockSpeed, amplitude = machinery.speed_map(
            np.sin(4 * np.pi * turns), FS, speed)
        strongest = frequency[np.argmax(amplitude, axis=0)]
        np.testing.assert_allclose(strongest, 2 * blockSpeed,
                                   atol=frequency[1])
        self.assertAlmostEqual(np.max(amplitude[:, -1]), 1., delta=0.1)

    def test_fault_frequencies_of_a_known_bearing(self):
        # A 6205 deep groove bearing: 9 balls of 7.94 mm on a pitch
        # diameter of 39.04 mm. In multiples of the shaft frequency:
        # 3.585, 5.415, 0.398 and 2.357.
        rates = machinery.bearing_frequencies(1., 9, 7.94, 39.04)
        self.assertAlmostEqual(rates['BPFO'], 3.585, places=3)
        self.assertAlmostEqual(rates['BPFI'], 5.415, places=3)
        self.assertAlmostEqual(rates['FTF'], 0.398, places=3)
        self.assertAlmostEqual(rates['BSF'], 2.357, places=3)
        # The two races share the passes of the balls.
        self.assertAlmostEqual(rates['BPFO'] + rates['BPFI'], 9.)

    def test_envelope_spectrum_shows_the_rate_of_the_impacts(self):
        # Impacts 107 times per second ringing at 2.5 kHz, under a
        # shaft vibration 10 times larger and noise.
        rng = np.random.default_rng(0)
        time = np.arange(4 * FS) / FS
        impacts = np.zeros(time.size)
        impacts[np.round(np.arange(0., 3.99, 1 / 107.) * FS).astype(int)] = 1.
        ring = np.exp(-np.arange(200) / 25.) \
            * np.sin(2 * np.pi * 2500. * np.arange(200) / FS)
        signal = 10 * np.sin(2 * np.pi * 30. * time) \
            + np.convolve(impacts, ring)[:time.size] \
            + 0.2 * rng.standard_normal(time.size)
        frequency, amplitude = machinery.envelope_spectrum(
            signal, FS, (1800., 3200.))
        search = (frequency > 20.) & (frequency < 180.)
        self.assertAlmostEqual(frequency[search][np.argmax(
            amplitude[search])], 107., delta=0.5)
        # In the plain spectrum that line is more than 60 dB below the
        # shaft vibration.
        plain = np.abs(np.fft.rfft(signal))
        f = np.fft.rfftfreq(signal.size, 1 / FS)
        self.assertLess(plain[np.argmin(np.abs(f - 107.))],
                        1e-3 * plain[np.argmin(np.abs(f - 30.))])

    def test_panel_views(self):
        panel = machinery.MachineryPanel(show=False, view='order spectrum')
        order, amplitude = panel.result
        self.assertAlmostEqual(order[np.argmax(amplitude)], 1., delta=0.02)
        panel.set(view='bearing envelope')
        frequency, amplitude = panel.result
        self.assertAlmostEqual(panel.faultRate, 60. * 3.585, delta=0.1)
        self.assertAlmostEqual(frequency[np.argmax(amplitude)],
                               panel.faultRate, delta=1.)
        panel.set(view='speed map')
        self.assertEqual(len(panel.result), 3)


if __name__ == '__main__':
    unittest.main()
