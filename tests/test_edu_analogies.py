"""
Tests for pytta.edu.analogies, the circuits of the electroacoustic
analogies. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import analogies


class TestCircuit(unittest.TestCase):

    def test_rc_divider(self):
        # 1 kohm and 1 uF: at 159.15 Hz, where w R C = 1, the capacitor
        # has 1 / (1 + j) of the source.
        circuit = analogies.Circuit()
        circuit.voltage('source', 'in', 0, 1.)
        circuit.resistor('in', 'out', 1000.)
        circuit.capacitor('out', 0, 1e-6)
        solution = circuit.solve([1000 / (2 * np.pi)])
        self.assertAlmostEqual(solution['out'][0], 1 / (1 + 1j))
        self.assertAlmostEqual(solution['source'][0], 1e-3 * 1j / (1 + 1j))

    def test_transformer_reflects_an_impedance_by_the_square_of_its_ratio(
            self):
        # 8 ohm behind a transformer of 5:1 are seen as 200 ohm.
        circuit = analogies.Circuit()
        circuit.voltage('source', 'primary', 0, 10.)
        circuit.transformer('primary', 0, 'secondary', 0, 5.)
        circuit.resistor('secondary', 0, 8.)
        solution = circuit.solve([100.])
        self.assertAlmostEqual(solution['secondary'][0], 2.)
        self.assertAlmostEqual(10. / solution['source'][0], 200.)

    def test_current_source_into_two_resistors(self):
        # 1 A into 6 ohm in parallel with 3 ohm: 2 V.
        circuit = analogies.Circuit()
        circuit.current('source', 0, 'node', 1.)
        circuit.resistor('node', 0, 6.)
        circuit.resistor('node', 0, 3.)
        self.assertAlmostEqual(circuit.solve([50.])['node'][0], 2.)


class TestAnalogies(unittest.TestCase):

    def test_elements_in_the_two_mechanical_analogies(self):
        # A mass is an inductor in the direct analogy and a capacitor in
        # the inverse one, and a resistance turns into its inverse.
        self.assertEqual(analogies.mechanical('mass', 0.02),
                         ('inductor', 0.02))
        self.assertEqual(analogies.mechanical('mass', 0.02, 'inverse'),
                         ('capacitor', 0.02))
        self.assertEqual(analogies.mechanical('compliance', 1e-3, 'inverse'),
                         ('inductor', 1e-3))
        self.assertEqual(analogies.mechanical('resistance', 4., 'inverse'),
                         ('resistor', 0.25))

    def test_mass_on_a_spring(self):
        # 10 g on 1 mm/N: 1 / (2 pi (1e-5)^(1/2)) = 50.3 Hz, where the
        # impedance is the resistance alone.
        Zm, f0 = analogies.mass_spring([50.329], 0.01, 1e-3, 2.)
        self.assertAlmostEqual(f0, 50.329, places=3)
        self.assertAlmostEqual(Zm[0], 2., delta=1e-3)

    def test_wine_bottle_sings_near_110_Hz(self):
        # Ca = V / (rho0 c0^2), and the neck as a mass and a resistance.
        # 750 ml with a neck of 70 mm and 9.5 mm of radius: the imaginary
        # part of the impedance crosses zero at 110 Hz.
        Ca = analogies.acoustic_compliance(750e-6)
        self.assertAlmostEqual(Ca, 750e-6 / (1.21 * 343. ** 2))
        Ma, Ra = analogies.tube(0.07, 0.0095)
        self.assertAlmostEqual(Ma,
                               4 / 3 * 1.21 * 0.07 / (np.pi * 90.25e-6))
        Za, f0 = analogies.bottle([f0 for f0 in (50., 150.)], 750e-6, 0.07,
                                  0.0095)
        self.assertAlmostEqual(f0, 1 / (2 * np.pi * np.sqrt(Ma * Ca)))
        self.assertAlmostEqual(f0, 109.9, delta=0.2)
        self.assertLess(Za[0].imag, 0.)
        self.assertGreater(Za[1].imag, 0.)
        self.assertAlmostEqual(Za[0].real, Ra)

    def test_loudspeaker_circuit_gives_the_closed_form(self):
        # The circuit with the transformer Bl:1 and the mechanical side in
        # inverse analogy gives Ze = Re + j w Le + Bl^2 / Zm and
        # v = Bl I / Zm.
        f = np.array([20., 41.1, 200., 1000.])
        w = 2 * np.pi * f
        Re, Le, Bl, Mm, Cm, Rm = 6., 0.5e-3, 7., 0.015, 1e-3, 1.5
        Zm = Rm + 1j * (w * Mm - 1 / (w * Cm))
        Ze, velocity = analogies.loudspeaker(f, Re, Le, Bl, Mm, Cm, Rm)
        np.testing.assert_allclose(Ze, Re + 1j * w * Le + Bl ** 2 / Zm)
        np.testing.assert_allclose(velocity, Bl * (1 / Ze) / Zm)
        # At the resonance, 41.1 Hz, the impedance is Re + Bl^2 / Rm.
        self.assertAlmostEqual(abs(Ze[1]), Re + Bl ** 2 / Rm, delta=0.1)

    def test_demonstrations(self):
        demo = analogies.BottleDemo(show=False)
        first = demo.resonance
        demo.set('volume', 1500.)
        self.assertAlmostEqual(demo.resonance, first / np.sqrt(2))
        demo.close()
        demo = analogies.LoudspeakerDemo(show=False)
        self.assertAlmostEqual(demo.resonance, 41.09, places=2)
        self.assertAlmostEqual(demo.peak, 6. + 49. / 1.5, delta=0.5)
        demo.set('Mm', 60.)
        self.assertAlmostEqual(demo.resonance, 41.09 / 2, places=2)
        demo.close()


if __name__ == '__main__':
    unittest.main()
