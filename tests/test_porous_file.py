"""
Tests for the flow resistivity fitted to an absorption coefficient
loaded from a file. Each test pins one rule.
"""
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import porousfit

THIRDS = np.array([100., 125., 160., 200., 250., 315., 400., 500., 630.,
                   800., 1000., 1250., 1600., 2000., 2500., 3150., 4000.])


class TestPorousFile(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        # A sample of 40 mm with 12 kPa s/m2 in front of 20 mm of air,
        # as a tube would give it in one-third octave bands.
        self.alpha = porousfit.layer_absorption(THIRDS, 12000., 0.04, 0.02)

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        self.folder.cleanup()

    def write(self, name, text):
        path = os.path.join(self.folder.name, name)
        with open(path, 'w') as file:
            file.write(text)
        return path

    def table(self, separator=',', decimal='.', scale=1.):
        lines = ['Sample A, tube of 100 mm', 'f [Hz]%salpha' % separator]
        for frequency, value in zip(THIRDS, scale * self.alpha):
            lines.append(('%.1f%s%.4f' % (frequency, separator, value)
                          ).replace('.', decimal) if decimal != '.'
                         else '%.1f%s%.4f' % (frequency, separator, value))
        return '\n'.join(lines) + '\n'

    def test_file_is_read_whatever_its_separator(self):
        # Comma, semicolon with decimal commas, tab, and spaces, each
        # with two lines of text on top.
        for name, separator, decimal in (('a.csv', ',', '.'),
                                         ('b.csv', ';', ','),
                                         ('c.txt', '\t', '.'),
                                         ('d.txt', '  ', '.')):
            frequency, alpha = porousfit.read_absorption(
                self.write(name, self.table(separator, decimal)))
            np.testing.assert_allclose(frequency, THIRDS)
            np.testing.assert_allclose(alpha, self.alpha, atol=1e-4)

    def test_percentages_unsorted_lines_and_what_is_not_absorption(self):
        # Percent values are taken to coefficients, and the lines are
        # put in rising order of frequency.
        lines = self.table(scale=100.).splitlines()
        shuffled = '\n'.join(lines[:2] + lines[2:][::-1]) + '\n'
        frequency, alpha = porousfit.read_absorption(
            self.write('p.csv', shuffled))
        np.testing.assert_allclose(frequency, THIRDS)
        np.testing.assert_allclose(alpha, self.alpha, atol=1e-4)
        with self.assertRaises(ValueError):
            porousfit.read_absorption(self.write('short.csv',
                                                 'f,alpha\n100,0.1\n'))
        # Levels in decibels are not an absorption coefficient.
        with self.assertRaises(ValueError):
            porousfit.read_absorption(self.write(
                'levels.csv', '100,-35\n200,-20\n400,-12\n'))

    def test_window_fits_the_measurement_of_a_file(self):
        panel = porousfit.PorousFitPanel(show=False)
        panel.load_data(self.write('m.csv', self.table()))
        self.assertEqual(panel.values['data'], 'file')
        np.testing.assert_allclose(panel.frequency, THIRDS)
        # With the thickness and the air gap of the measurement, the
        # flow resistivity is found.
        panel.set(thickness=40., gap=20.)
        self.assertAlmostEqual(panel.result['flowResistivity'], 12000.,
                               delta=120.)
        self.assertLess(panel.result['residual'], 0.002)
        self.assertEqual(panel.verdict, 'the model follows the measurement')
        np.testing.assert_allclose(panel.fitted, self.alpha, atol=0.005)
        # The sliders of the simulation no longer change the result.
        found = panel.result['flowResistivity']
        panel.set(sigma=40., error=0.08)
        self.assertEqual(panel.result['flowResistivity'], found)

    def test_wrong_thickness_shows_in_the_residual(self):
        panel = porousfit.PorousFitPanel(show=False)
        panel.load_data(self.write('m.csv', self.table()))
        panel.set(thickness=40., gap=20.)
        right = panel.result['residual']
        panel.set(thickness=100., gap=0.)
        self.assertGreater(panel.result['residual'], 20 * right)
        self.assertNotAlmostEqual(panel.result['flowResistivity'], 12000.,
                                  delta=1000.)

    def test_highest_frequency_limits_what_the_fit_uses(self):
        panel = porousfit.PorousFitPanel(show=False)
        panel.load_data(self.write('m.csv', self.table()))
        panel.set(thickness=40., gap=20., top=1000.)
        self.assertEqual(int(panel.used.sum()), 11)
        self.assertAlmostEqual(panel.result['flowResistivity'], 12000.,
                               delta=400.)
        # The curve is still drawn over the whole measurement.
        self.assertEqual(panel.fitted.size, THIRDS.size)
        # Back to the simulation.
        panel.set(data='simulated', sigma=15., error=0., gap=0., top=4000.)
        self.assertAlmostEqual(panel.result['flowResistivity'], 15000.,
                               delta=150.)

    def test_load_button(self):
        panel = porousfit.PorousFitPanel(show=False)
        panel._dataBox.set_val(os.path.join(self.folder.name, 'none.csv'))
        panel._load_clicked()
        self.assertIn('could not load', panel.message)
        self.assertEqual(panel.values['data'], 'simulated')
        panel._dataBox.set_val(self.write('m.csv', self.table()))
        panel._load_clicked()
        # The name of the file is shown without its folders.
        self.assertEqual(panel.message, 'loaded m.csv')
        self.assertEqual(panel.values['data'], 'file')
        # The table that Export writes holds the measurement and the
        # fitted curve.
        names = [curve['name'] for curve in panel.data()]
        self.assertEqual(names, ['measured', 'fitted'])


if __name__ == '__main__':
    unittest.main()
