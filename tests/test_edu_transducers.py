"""
Tests for pytta.edu.transducers, the muffler circuit and the microphone
capsules of the electroacoustics course. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import transducers

RHO0, C0 = 1.21, 343.


class TestTransducers(unittest.TestCase):

    def test_muffler_resonance_falls_with_the_volume(self):
        # The chamber resonates with the two tubes side by side. Four
        # times the volume halves the resonance, and well above it the
        # response falls 24 dB per octave or more, which is what a
        # muffler is for.
        f = np.geomspace(5., 2000., 2000)
        response, f0 = transducers.muffler(f, 2e-3, 0.1, 0.01)
        _, larger = transducers.muffler(f, 8e-3, 0.1, 0.01)
        self.assertAlmostEqual(larger, f0 / 2)
        level = 20 * np.log10(np.abs(response))
        peak = f[np.argmax(level[f < 400])]
        self.assertAlmostEqual(peak, f0, delta=0.05 * f0)
        high = np.interp([8 * f0, 16 * f0], f, level)
        self.assertLess(high[1] - high[0], -6.)

    def test_radiation_mass_and_resistance_of_a_tube_mouth(self):
        Rra, Mra = transducers.piston_radiation([100.], 0.01)
        self.assertAlmostEqual(Rra[0], RHO0 * (2 * np.pi * 100.) ** 2
                               / (2 * np.pi * C0))
        self.assertAlmostEqual(Mra, 8 * RHO0 / (3 * np.pi ** 2 * 0.01))

    def test_condenser_microphone_is_flat_below_its_resonance(self):
        # A half-inch capsule: a = 6 mm, h0 = 20 um, E0 = 200 V. The air
        # behind the diaphragm has h0 / (rho0 c0^2 S), and far below the
        # resonance the sensitivity is E0 S C / h0, some tens of mV/Pa.
        radius, gap, E0 = 0.006, 20e-6, 200.
        Mm, Cm, Rm = 5e-6, 5e-5, 0.8
        sensitivity, f0, flat = transducers.condenser_microphone(
            [50., 100.], radius, gap, E0, Mm, Cm, Rm)
        area = np.pi * radius ** 2
        air = gap / (RHO0 * C0 ** 2 * area)
        total = Cm * air / (Cm + air)
        self.assertAlmostEqual(flat, E0 * area * total / gap)
        self.assertAlmostEqual(f0, 1 / (2 * np.pi * np.sqrt(Mm * total)))
        np.testing.assert_allclose(np.abs(sensitivity), flat, rtol=2e-3)
        self.assertTrue(1e-3 < flat < 0.2)
        self.assertGreater(f0, 5000.)

    def test_dynamic_microphone_at_its_resonance(self):
        # Bl S / Rm where the reactances cancel.
        Bl, area, Mm, Cm, Rm = 5., 3e-4, 2e-4, 1.4e-4, 2.
        f0 = 1 / (2 * np.pi * np.sqrt(Mm * Cm))
        sensitivity, resonance = transducers.dynamic_microphone(
            [f0], Bl, area, Mm, Cm, Rm)
        self.assertAlmostEqual(resonance, f0)
        self.assertAlmostEqual(sensitivity[0], Bl * area / Rm)

    def test_gradient_microphone_is_a_figure_of_eight(self):
        # Above its resonance it gives Bl S d / (c0 Mm) on the axis at
        # every frequency, nothing from the side, and the opposite sign
        # from behind.
        arguments = (1., 2e-4, 0.01, 2e-6, 0.05, 1e-3)
        # The resonance of this ribbon is at 503 Hz.
        front, flat = transducers.gradient_microphone([8000., 16000.],
                                                      *arguments)
        np.testing.assert_allclose(np.abs(front), flat, rtol=5e-3)
        self.assertAlmostEqual(flat, 1. * 2e-4 * 0.01 / (C0 * 2e-6))
        side, _ = transducers.gradient_microphone([2000.], *arguments,
                                                  theta=np.pi / 2)
        self.assertAlmostEqual(abs(side[0]), 0., delta=1e-12)
        back, _ = transducers.gradient_microphone([8000.], *arguments,
                                                  theta=np.pi)
        self.assertAlmostEqual(back[0], -front[0])

    def test_demonstrations(self):
        demo = transducers.MufflerCircuitDemo(show=False)
        first = demo.resonance
        demo.set('volume', 8.)
        self.assertAlmostEqual(demo.resonance, first / 2)
        demo.close()
        demo = transducers.MicrophoneResponseDemo(show=False)
        # The condenser is flat below its resonance of 1 kHz, the
        # gradient capsule above it, and the dynamic one around it.
        self.assertLess(demo.flatBand[0], 25.)
        demo.set('kind', 'pressure gradient')
        self.assertGreater(demo.flatBand[1], 19000.)
        self.assertGreater(demo.flatBand[0], 500.)
        demo.set(kind='dynamic', quality=0.1)
        low, high = demo.flatBand
        self.assertTrue(low < 1000. < high)
        self.assertGreater(high / low, 50.)
        demo.close()


if __name__ == '__main__':
    unittest.main()
