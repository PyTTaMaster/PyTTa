"""
Tests for pytta.apps.studio, the menu of the interactive tools. Each test
pins one rule.
"""
import importlib
import inspect
import io
import os
import unittest
from contextlib import redirect_stdout

os.environ.setdefault('MPLBACKEND', 'Agg')

import pytta
from pytta.apps import studio
from pytta.edu._demo import Demo


class TestStudio(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_every_tool_of_the_menu_opens(self):
        names = [tool['name'] for tool in studio.catalogue()]
        self.assertEqual(len(names), len(set(names)))
        for tool in studio.catalogue():
            window = studio.open_tool(tool['name'], show=False)
            self.assertEqual(type(window).__name__, tool['class'])
            self.assertTrue(hasattr(window, 'figure'), tool['name'])
            self.assertTrue(tool['about'])

    def test_every_panel_of_a_listed_module_is_in_the_menu(self):
        # A window written in a module of the menu and left out of it
        # would not be reachable.
        listed = {(tool['module'], tool['class'])
                  for tool in studio.catalogue()}
        for moduleName in {tool['module'] for tool in studio.catalogue()}:
            module = importlib.import_module(moduleName)
            for name, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, Demo) and cls is not Demo \
                        and cls.__module__ == moduleName \
                        and name.endswith('Panel'):
                    self.assertIn((moduleName, name), listed)

    def test_menu_has_a_button_for_each_tool_and_opens_it(self):
        menu = studio.Studio(show=False)
        self.assertEqual(set(menu.buttons),
                         {tool['name'] for tool in studio.catalogue()})
        first = studio.catalogue()[0]
        window = menu.open(first['name'], show=False)
        self.assertEqual(type(window).__name__, first['class'])
        self.assertEqual(menu.windows, [window])
        # Pointing at a button shows what the tool is.
        axes = menu.buttons[first['name']].ax

        class Event(object):
            inaxes = axes
        menu._hover(Event())
        self.assertEqual(menu._status.get_text(), first['about'])

    def test_open_by_class_name_and_unknown_name(self):
        first = studio.catalogue()[0]
        window = studio.open_tool(first['class'], show=False)
        self.assertEqual(type(window).__name__, first['class'])
        with self.assertRaises(ValueError):
            studio.open_tool('No such tool')

    def test_tools_take_the_dark_look_of_the_menu_and_keep_it(self):
        from matplotlib.colors import to_hex
        from pytta.edu._demo import DARK, get_theme
        for tool in studio.catalogue():
            window = studio.open_tool(tool['name'], show=False)
            if not hasattr(window, 'theme'):
                continue
            self.assertEqual(window.theme, 'dark', tool['name'])
            self.assertEqual(to_hex(window.figure.get_facecolor()),
                             DARK['background'])
            # After a change the plots are drawn again, still dark, and
            # nothing is left in black on the dark background.
            name = (window.sliders or window.choices)[0][0]
            window.set(name, window.values[name])
            for axes in window.figure.axes:
                self.assertEqual(to_hex(axes.get_facecolor()), DARK['axes'])
                for line in axes.lines:
                    self.assertNotIn(to_hex(line.get_color()),
                                     ('#000000', '#595959'), tool['name'])
        # The theme of the session is left as it was, and a tool can
        # still be opened in the light look.
        self.assertEqual(get_theme(), 'light')
        first = [tool for tool in studio.catalogue()
                 if tool['subject'] != 'Teaching'][0]
        light = studio.open_tool(first['name'], show=False, theme='light')
        self.assertEqual(to_hex(light.figure.get_facecolor()), '#ffffff')

    def test_command_line_lists_the_tools(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(studio.main(['--list']), 0)
            self.assertEqual(studio.main(['No such tool']), 2)
        for tool in studio.catalogue():
            self.assertIn(tool['name'], output.getvalue())


if __name__ == '__main__':
    unittest.main()
