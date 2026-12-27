"""
Tests for pytta.edu.tuning, the temperaments and their beats. Each test
pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import tuning


class TestTuning(unittest.TestCase):

    def test_commas(self):
        # Twelve pure fifths pass seven octaves by 23.46 cents, and four
        # pass a pure major third and two octaves by 21.51 cents.
        self.assertAlmostEqual(tuning.cents(tuning.PYTHAGOREAN_COMMA), 23.46,
                               places=2)
        self.assertAlmostEqual(tuning.cents(tuning.SYNTONIC_COMMA), 21.51,
                               places=2)
        self.assertAlmostEqual(tuning.cents(1.5 ** 4 / 4 / 1.25),
                               tuning.cents(tuning.SYNTONIC_COMMA))

    def test_fifths_and_thirds_of_each_temperament(self):
        # In cents, with a pure fifth of 701.96 and a pure major third of
        # 386.31: equal has 700 and 400, Pythagorean a pure fifth and a
        # third of 407.82, meantone a fifth of 696.58 and a pure third,
        # and just intonation both pure.
        expected = {'equal': (700., 400.), 'Pythagorean': (701.955, 407.82),
                    'meantone': (696.578, 386.314),
                    'just': (701.955, 386.314)}
        for name, (fifth, third) in expected.items():
            ratios = tuning.TEMPERAMENTS[name]
            self.assertAlmostEqual(tuning.cents(ratios[7]), fifth, places=2)
            self.assertAlmostEqual(tuning.cents(ratios[4]), third, places=2)
            self.assertEqual(ratios[0], 1.)
            self.assertTrue(np.all(np.diff(ratios) > 0))

    def test_beats_of_tempered_intervals(self):
        # On 220 Hz in equal temperament: the fifth, 329.63 Hz, beats at
        # |3 x 220 - 2 x 329.63| = 0.74 Hz, and the major third,
        # 277.18 Hz, at |5 x 220 - 4 x 277.18| = 8.73 Hz. Pure ones do
        # not beat.
        notes = tuning.scale('equal', 220.)
        self.assertAlmostEqual(tuning.beat_rate(notes[0], notes[7], 1.5),
                               0.745, places=3)
        self.assertAlmostEqual(tuning.beat_rate(notes[0], notes[4], 1.25),
                               8.731, places=3)
        just = tuning.scale('just', 220.)
        self.assertAlmostEqual(tuning.beat_rate(just[0], just[7], 1.5), 0.)
        self.assertAlmostEqual(tuning.beat_rate(just[0], just[4], 1.25), 0.)

    def test_stiff_string_partials_are_sharp(self):
        # B = 0.0004: the second partial is 2 (1.0016)^(1/2) = 2.0016
        # times the fundamental, 1.4 cents sharp, and the eighth is
        # 22 cents sharp.
        partials = tuning.stiff_string_partials(100., 0.0004)
        self.assertAlmostEqual(partials[1], 200.16, places=2)
        self.assertAlmostEqual(tuning.cents(partials[7] / 800.), 21.9,
                               places=1)
        np.testing.assert_allclose(tuning.stiff_string_partials(100., 0.),
                                   100. * np.arange(1, 9))

    def test_demonstration(self):
        demo = tuning.TemperamentDemo(show=False)
        np.testing.assert_allclose(demo.deviation(), 0., atol=1e-9)
        self.assertAlmostEqual(demo.beats, 0.745, places=3)
        demo.set(temperament='meantone', interval='major third')
        self.assertAlmostEqual(demo.beats, 0., places=6)
        self.assertAlmostEqual(demo.deviation()[4], -13.69, places=2)
        samples, rate = demo.sound()
        self.assertEqual(samples.size, 4 * rate)
        demo.close()
        with self.assertRaises(ValueError):
            tuning.scale('well')


if __name__ == '__main__':
    unittest.main()
