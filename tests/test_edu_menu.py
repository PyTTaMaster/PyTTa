"""
Tests for pytta.edu.menu, the menu of the demonstrations. Each test pins
one rule.
"""
import inspect
import os
import subprocess
import sys
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import pytta
from pytta.edu import menu
from pytta.edu._demo import Demo


class TestMenu(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        pytta.edu.set_language('en')

    def test_catalogue_has_every_window_of_the_package(self):
        # Every demonstration class of every module of pytta.edu is in
        # the catalogue, under a subject.
        found = set()
        for name in pytta.edu.__all__:
            module = getattr(pytta.edu, name)
            if not inspect.ismodule(module):
                continue
            for className, cls in inspect.getmembers(module,
                                                     inspect.isclass):
                if issubclass(cls, Demo) and cls is not Demo \
                        and cls.__module__ == module.__name__:
                    found.add('%s.%s' % (name, className))
        listed = {entry['name'] for entry in menu.catalogue()}
        self.assertEqual(listed, found)
        self.assertGreaterEqual(len(listed), 25)

    def test_open_by_full_or_short_name(self):
        demo = menu.open_demo('waves.BeatsDemo', show=False, f2=450.)
        self.assertEqual(demo.beats, 10.)
        self.assertIsInstance(menu.open_demo('BottleDemo', show=False),
                              pytta.edu.analogies.BottleDemo)
        with self.assertRaises(ValueError) as error:
            menu.open_demo('NoSuchDemo')
        self.assertIn('waves.BeatsDemo', str(error.exception))

    def test_launcher_has_a_button_for_each_window(self):
        launcher = menu.Launcher(show=False)
        self.assertEqual(set(launcher._buttons),
                         {entry['name'] for entry in menu.catalogue()})
        demo = launcher.open('boxes.BoxDesigner')
        self.assertIs(launcher.opened[0], demo)

    def test_command_line(self):
        text = menu.main(['--list', '--lang', 'pt'])
        self.assertIn('Eletroacústica', text)
        self.assertIn('analogies.LoudspeakerDemo', text)
        self.assertIn('Alto-falante eletrodinâmico', text)
        window = menu.main(['arrays.ArrayDemo', '--no-show'])
        self.assertIsInstance(window, pytta.edu.arrays.ArrayDemo)
        self.assertIsInstance(menu.main(['--no-show']), menu.Launcher)

    def test_module_runs_from_the_shell(self):
        result = subprocess.run(
            [sys.executable, '-m', 'pytta.edu', '--list'],
            capture_output=True, text=True, timeout=120,
            cwd=os.path.join(os.path.dirname(__file__), '..'),
            env=dict(os.environ, MPLBACKEND='Agg'))
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        self.assertIn('signals.SamplingDemo', result.stdout)


if __name__ == '__main__':
    unittest.main()
