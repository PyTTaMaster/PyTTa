"""
Tests for the language setting of the demonstration windows of pytta.edu.
Each test pins one rule.
"""
import inspect
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import pytta
from pytta.edu import waves
from pytta.edu._demo import Demo
from pytta.edu._language import _PT, translate


def demonstrations():
    for name in pytta.edu.__all__:
        module = getattr(pytta.edu, name)
        if not inspect.ismodule(module):
            continue
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, Demo) and cls is not Demo:
                yield cls


class TestLanguage(unittest.TestCase):

    def tearDown(self):
        pytta.edu.set_language('en')

    def test_every_control_of_every_window_has_a_translation(self):
        missing = set()
        for cls in demonstrations():
            texts = [cls.title] + [slider[1] for slider in cls.sliders]
            for _, label, options in cls.choices:
                texts += [label] + list(options)
            missing |= {text for text in texts if text not in _PT}
        self.assertEqual(missing, set())

    def test_every_axis_label_and_legend_has_a_translation(self):
        # The labels and legends that the windows draw, apart from names
        # of people and symbols.
        import matplotlib.pyplot as plt
        from pytta.edu._language import NEUTRAL
        missing = set()
        for cls in demonstrations():
            demo = cls(show=False)
            for axes in demo.figure.axes:
                texts = [axes.get_xlabel(), axes.get_ylabel()]
                if axes.get_legend() is not None:
                    texts += [text.get_text() for text
                              in axes.get_legend().get_texts()]
                missing |= {text for text in texts if text
                            and text not in _PT and text not in NEUTRAL}
            plt.close(demo.figure)
        self.assertEqual(missing, set())

    def test_plots_follow_the_language_after_a_change(self):
        # The labels are translated when the window is built and again
        # after a control moves, also where the plot is drawn anew.
        from pytta.edu import roomdesign
        pytta.edu.set_language('pt')
        demo = waves.RoomModeDemo(show=False)
        demo.set(nx=2)
        self.assertEqual(demo.axes.get_xlabel(), 'x [m]')
        demo.close()
        demo = roomdesign.RoomDesigner(show=False)
        demo.set('ceiling', 'mineral fibre ceiling tile')
        self.assertEqual(demo.axes.get_ylabel(), 'Tempo de reverberação [s]')
        self.assertEqual(demo.axes.get_xlabel(), 'Banda de oitava [Hz]')
        self.assertIn('alvo, com 20 % de margem',
                      [text.get_text() for text
                       in demo.axes.get_legend().get_texts()])
        demo.close()
        demo = pytta.edu.listening.PrecedenceDemo(show=False)
        self.assertEqual([tick.get_text() for tick
                          in demo.axes.get_yticklabels()],
                         ['direita', 'esquerda'])
        demo.close()

    def test_language_changes_what_the_window_shows(self):
        self.assertEqual(translate('Beats'), 'Beats')
        pytta.edu.set_language('pt')
        self.assertEqual(pytta.edu.get_language(), 'pt')
        demo = waves.StandingWaveDemo(show=False)
        self.assertEqual(demo.figure._suptitle.get_text(),
                         'Onda estacionária em um tubo')
        self.assertEqual(demo._sliderWidgets['length'].label.get_text(),
                         'Comprimento [m]')
        self.assertEqual([text.get_text() for text
                          in demo._choiceWidgets['ends'].labels],
                         ['fechado-fechado', 'aberto-aberto',
                          'fechado-aberto'])
        demo.close()
        with self.assertRaises(ValueError):
            pytta.edu.set_language('es')

    def test_values_stay_in_english(self):
        # A click on the translated option gives the option of the code,
        # and `set` takes the English value and moves the widget.
        pytta.edu.set_language('pt')
        demo = waves.StandingWaveDemo(show=False)
        demo._choiceWidgets['ends'].set_active(2)
        self.assertEqual(demo.values['ends'], 'closed-open')
        self.assertAlmostEqual(demo.frequency, 85.75)
        demo.set('ends', 'open-open')
        self.assertEqual(demo._choiceWidgets['ends'].value_selected,
                         'aberto-aberto')
        demo.close()


if __name__ == '__main__':
    unittest.main()
