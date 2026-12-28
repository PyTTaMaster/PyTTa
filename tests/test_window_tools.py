"""
Tests for what every window offers to take its work out: the table of
its curves, the code that reproduces it, and its settings. Each test
pins one rule.
"""
import csv
import json
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import crossover, multilayer
from pytta.apps import studio
from pytta.edu import menu, waves
from pytta.edu._demo import Demo


def every_window():
    # One window of each kind that the two menus offer.
    for tool in studio.catalogue():
        if tool['subject'] != 'Teaching':
            window = studio.open_tool(tool['name'], show=False,
                                      theme='light')
            if isinstance(window, Demo):
                yield tool['name'], window
    for entry in menu.catalogue():
        yield entry['name'], entry['class'](show=False)


class TestWindowTools(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.before = os.getcwd()
        os.chdir(self.folder.name)

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        os.chdir(self.before)
        self.folder.cleanup()

    def test_table_holds_the_curves_and_the_controls(self):
        window = multilayer.WallPanel(show=False, cavity=100.)
        self.assertEqual(window.export('wall.csv'), 2)
        with open('wall.csv', newline='') as file:
            lines = file.read().splitlines()
        # The title, the class and the value of each control on top.
        self.assertEqual(lines[0], '# Multilayer wall')
        self.assertEqual(lines[1], '# pytta.multilayer.WallPanel')
        self.assertIn('# cavity = 100.0', lines)
        self.assertIn('# wall = double, filled', lines)
        rows = list(csv.reader(line for line in lines
                               if not line.startswith('#')))
        self.assertEqual(len(rows[0]), 4)
        self.assertTrue(rows[0][2].startswith('Frequency [Hz] | this wall'))
        table = np.array(rows[1:], dtype=float)
        # The numbers are those of the window, to the last digit.
        np.testing.assert_array_equal(table[:, 3], window.R)
        np.testing.assert_array_equal(table[:, 2], multilayer.BANDS)

    def test_curves_of_different_lengths_and_marks_left_out(self):
        window = crossover.CrossoverPanel(show=False)
        curves = window.data()
        self.assertEqual([curve['name'] for curve in curves[:3]],
                         ['woofer', 'tweeter', 'sum'])
        self.assertEqual(curves[0]['y label'], 'Level [dB]')
        np.testing.assert_array_equal(curves[2]['y'], window.level['sum'])
        # A window whose plots have other lengths, and lines that only
        # mark a value: the table has empty cells and no mark.
        modal = studio.open_tool('Modal analysis', show=False)
        lengths = {curve['x'].size for curve in modal.data()}
        self.assertGreater(len(lengths), 1)
        self.assertTrue(all(curve['x'].size > 2 for curve in modal.data()))
        modal.export('modal.csv')
        with open('modal.csv') as file:
            self.assertIn(',,', file.read())

    def test_code_opens_the_same_window(self):
        window = multilayer.WallPanel(show=False, wall='double, empty',
                                      mass=14.)
        code = window.code()
        self.assertIn('from pytta.multilayer import WallPanel', code)
        self.assertIn("wall='double, empty'", code)
        self.assertIn('# window.Rw', code)
        namespace = {}
        exec(code.replace('show=True', 'show=False'), namespace)
        again = namespace['window']
        self.assertEqual(again.values, window.values)
        self.assertEqual(again.Rw, window.Rw)
        self.assertEqual(window.results(), ['R', 'Rw', 'single', 'singleRw'])

    def test_settings_are_stored_and_recalled(self):
        window = crossover.CrossoverPanel(show=False)
        window.set(kind='Butterworth 3', frequency=800., offset=20.)
        window.save_settings('mine.json')
        with open('mine.json') as file:
            self.assertEqual(json.load(file)['class'],
                             'pytta.crossover.CrossoverPanel')
        other = crossover.CrossoverPanel(show=False)
        other.load_settings('mine.json')
        self.assertEqual(other.values, window.values)
        self.assertAlmostEqual(other.ripple, window.ripple)
        # The settings of one window are not taken by another.
        with self.assertRaises(ValueError):
            multilayer.WallPanel(show=False).load_settings('mine.json')

    def test_buttons_write_files_named_after_the_window(self):
        window = waves.BeatsDemo(show=False)
        self.assertEqual(list(window._toolButtons),
                         ['Export', 'Code', 'Store', 'Recall'])
        window._export_clicked()
        self.assertTrue(os.path.exists('BeatsDemo.csv'))
        self.assertTrue(os.path.exists('BeatsDemo.png'))
        self.assertIn('exported BeatsDemo.csv',
                      window.figure._suptitle.get_text())
        window._store_clicked()
        first = dict(window.values)
        name = window.sliders[0][0]
        window.set(name, window.sliders[0][2])
        window._recall_clicked()
        self.assertEqual(window.values, first)
        window._code_clicked()
        with open('BeatsDemo_code.py') as file:
            self.assertEqual(file.read(), window.code())
        # Nothing to recall: said in the window, not raised.
        fresh = crossover.CrossoverPanel(show=False)
        fresh._recall_clicked()
        self.assertIn('FileNotFoundError', fresh.message)

    def test_every_window_of_the_menus_exports_and_gives_its_code(self):
        count = 0
        for name, window in every_window():
            count += 1
            window.export('table.csv')
            with open('table.csv') as file:
                self.assertTrue(file.readline().startswith('# '), name)
            namespace = {}
            exec(window.code().replace('show=True', 'show=False'), namespace)
            self.assertEqual(namespace['window'].values, window.values, name)
            self.assertEqual(len(window._toolButtons), 4, name)
            import matplotlib.pyplot as plt
            plt.close('all')
        self.assertGreater(count, 45)


if __name__ == '__main__':
    unittest.main()
