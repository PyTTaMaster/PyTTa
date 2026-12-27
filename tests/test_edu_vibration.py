"""
Tests for pytta.edu.vibration, the isolator and the dynamic absorber.
Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import vibration


class TestVibration(unittest.TestCase):

    def test_transmissibility_crosses_one_at_root_two(self):
        # At r = 2^(1/2) it is 1 for any damping. At resonance it is
        # (1 + 4 z^2)^(1/2) / (2 z), and at r = 3 with no damping 1 / 8.
        for damping in (0.01, 0.2, 0.7):
            self.assertAlmostEqual(
                vibration.transmissibility(np.sqrt(2), damping), 1.)
        self.assertAlmostEqual(vibration.transmissibility(1., 0.1),
                               np.sqrt(1.04) / 0.2)
        self.assertAlmostEqual(vibration.transmissibility(3., 0.), 0.125)
        # Above the crossing, more damping isolates less.
        self.assertGreater(vibration.transmissibility(3., 0.3),
                           vibration.transmissibility(3., 0.05))

    def test_magnification_at_resonance_is_one_over_two_zeta(self):
        self.assertAlmostEqual(vibration.magnification(1., 0.05), 10.)
        self.assertAlmostEqual(vibration.magnification(0., 0.05), 1.)

    def test_natural_frequency_from_the_static_deflection(self):
        # 10 mm: (9.81 / 0.01)^(1/2) / (2 pi) = 4.98 Hz, and four times
        # the deflection halves it.
        self.assertAlmostEqual(vibration.natural_frequency(0.010), 4.985,
                               places=3)
        self.assertAlmostEqual(vibration.natural_frequency(0.040),
                               4.985 / 2, places=3)

    def test_tuned_absorber_stops_the_structure_at_its_frequency(self):
        # With no damping the structure does not move at r = 1, and the
        # two new resonances are the roots of
        # r^4 - (2 + mu) r^2 + 1 = 0: 0.854 and 1.171 for mu = 0.1.
        structure, absorber = vibration.absorber_response([1.], 0.1)
        self.assertAlmostEqual(structure[0], 0., delta=1e-12)
        # The absorber then moves F / k2, with k2 = mu k1.
        self.assertAlmostEqual(absorber[0], 1 / 0.1)
        r = np.linspace(0.7, 1.3, 60001)
        response, _ = vibration.absorber_response(r, 0.1)
        roots = np.sqrt((2.1 + np.array([-1, 1]) * np.sqrt(2.1 ** 2 - 4))
                        / 2)
        for root in roots:
            near = np.abs(r - root) < 0.02
            self.assertAlmostEqual(r[near][np.argmax(response[near])], root,
                                   delta=1e-4)

    def test_optimum_absorber_has_two_equal_peaks(self):
        # mu = 0.1: tuning 1 / 1.1, damping (0.3 / (8 x 1.331))^(1/2) =
        # 0.168, and peaks near (1 + 2 / mu)^(1/2) = 4.58.
        tuning, damping, peak = vibration.optimum_absorber(0.1)
        self.assertAlmostEqual(tuning, 1 / 1.1)
        self.assertAlmostEqual(damping, 0.1679, places=4)
        self.assertAlmostEqual(peak, 4.583, places=3)
        r = np.linspace(0.6, 1.3, 7001)
        response, _ = vibration.absorber_response(r, 0.1, tuning, damping)
        left = np.max(response[r < 0.95])
        right = np.max(response[r >= 0.95])
        self.assertAlmostEqual(left, right, delta=0.05 * peak)
        self.assertAlmostEqual(max(left, right), peak, delta=0.03 * peak)

    def test_demonstrations(self):
        demo = vibration.IsolatorDemo(show=False)
        # 1500 rpm is 25 Hz, on a mounting of 7.05 Hz: r = 3.55.
        self.assertAlmostEqual(demo.naturalFrequency, 7.05, places=2)
        self.assertLess(demo.transmitted, 0.12)
        demo.set('deflection', 0.5)
        self.assertGreater(demo.transmitted, 1.)
        self.assertIn('amplifies', demo.axes.get_title())
        demo.close()
        demo = vibration.AbsorberDemo(show=False)
        plain = demo.peak
        demo.set('preset', 'optimum')
        self.assertLess(demo.peak, 0.3 * plain)
        demo.close()


if __name__ == '__main__':
    unittest.main()
