"""
Tests for pytta.edu.notebook, the demonstrations with the controls of a
Jupyter notebook. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

import pytta
from pytta.edu import notebook, waves, listening

try:
    import ipywidgets
except ImportError:  # pragma: no cover
    ipywidgets = None


@unittest.skipIf(ipywidgets is None, 'ipywidgets is not installed')
class TestNotebook(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        pytta.edu.set_language('en')

    def test_controls_of_the_notebook_drive_the_demonstration(self):
        box = notebook.interact(waves.StandingWaveDemo, mode=2)
        self.assertEqual(box.controls['mode'].value, 2.)
        box.controls['mode'].value = 3.
        self.assertEqual(box.demo.values['mode'], 3.)
        box.controls['ends'].value = 'closed-open'
        self.assertAlmostEqual(box.demo.frequency, 428.75)
        self.assertIsInstance(box, ipywidgets.VBox)

    def test_controls_drawn_in_the_figure_are_hidden(self):
        box = notebook.interact(waves.StandingWaveDemo)
        demo = box.demo
        self.assertFalse(demo._sliderWidgets['mode'].ax.get_visible())
        self.assertFalse(demo._choiceWidgets['ends'].ax.get_visible())
        self.assertTrue(demo.axes.get_visible())

    def test_labels_follow_the_language_and_values_stay_in_english(self):
        pytta.edu.set_language('pt')
        box = notebook.interact(waves.StandingWaveDemo)
        self.assertEqual(box.controls['length'].description,
                         'Comprimento [m]')
        self.assertEqual(box.controls['ends'].options[2],
                         ('fechado-aberto', 'closed-open'))
        self.assertEqual(box.controls['play'].description, 'Tocar')

    def test_sound_goes_to_the_player_of_the_browser(self):
        from IPython.display import Audio
        player = notebook.audio(waves.BeatsDemo(show=False))
        self.assertIsInstance(player, Audio)
        # It holds the sound as a WAV file, three seconds of it.
        self.assertEqual(player.data[:4], b'RIFF')
        self.assertGreater(len(player.data), 3 * 44100)
        # A stereo demonstration is accepted too.
        stereo = notebook.audio(listening.PrecedenceDemo(show=False))
        self.assertIsInstance(stereo, Audio)

    def test_show_takes_an_instance_too(self):
        demo = waves.BeatsDemo(show=False)
        box = notebook.show(demo, f2=450.)
        self.assertIs(box.demo, demo)
        self.assertEqual(demo.beats, 10.)
        with self.assertRaises(TypeError):
            notebook.interact('BeatsDemo')


if __name__ == '__main__':
    unittest.main()
